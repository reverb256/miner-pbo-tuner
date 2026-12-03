//! miner-pbo-tuner v2 — Comprehensive GPU miner governor.
//!
//! Extends AMD's Precision Boost Overdrive concept to control THREE levers
//! per GPU:
//!   * Power limit (W)
//!   * Core clock offset (MHz)
//!   * Memory clock offset (MHz)
//!
//! Tracks ALL thermals per GPU:
//!   * GPU die temperature (°C)
//!   * Power draw (W) — thermal load indicator
//!   * Core & memory clocks (MHz) — performance state
//!   * Utilization (%) — workload intensity
//!
//! Circuit-aware: groups GPUs by electrical circuit, enforces a shared
//! power budget per circuit, and staggers adjustments to prevent inrush
//! current spikes.
//!
//! Control loop:
//!   1. Read all GPU metrics (temp, power, clocks, util)
//!   2. Sum per-circuit power draw
//!   3. Thermal PID per GPU: error = target_temp - current_temp
//!   4. Circuit PID per circuit: error = budget - total_draw
//!   5. Each GPU's adjustment = min(thermal_desire, circuit_scale)
//!   6. Stagger: apply to ONE GPU per control cycle
//!
//! Memory temperature is NOT exposed by singe-nvml 0.2.0's TemperatureSensor
//! (only Gpu and GpuMax variants exist), so we track GPU die temp + power
//! draw as the thermal signal.

use anyhow::{Context, Result};
use clap::Parser;
use serde::{Deserialize, Serialize};
use singe_nvml::{
    device::Device,
    library::Library,
    types::{ClockId, ClockOffset, ClockType, InitFlags, PerformanceState, TemperatureSensor},
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

/// Control loop interval — 50ms userspace polling.
const CONTROL_INTERVAL_MS: u64 = 50;

/// Minimum interval between adjustments to the same GPU (ms).
const MIN_ADJUST_INTERVAL_MS: u64 = 250;

/// Maximum single clock adjustment step (MHz).
const MAX_CLOCK_STEP_MHZ: i32 = 13;

/// Deadband (°C) — no adjustment within this range of target.
const DEADBAND_C: f64 = 2.0;

/// Panic temperature — slam everything to minimum.
const PANIC_TEMP_C: f64 = 85.0;

/// GPU die temp below which we consider recovery from emergency.
const RECOVERY_TEMP_C: f64 = 80.0;

/// Minimum meaningful power change (W).
const MIN_POWER_DELTA_W: f64 = 0.5;

/// Minimum meaningful clock change (MHz).
const MIN_CLOCK_DELTA_MHZ: i32 = 13;

/// Default per-circuit power budget (W).
const DEFAULT_CIRCUIT_BUDGET_W: f64 = 1000.0;

/// PID controller state.
struct PidController {
    kp: f64,
    ki: f64,
    kd: f64,
    integral: f64,
    prev_error: f64,
    prev_time: Instant,
    integral_max: f64,
}

impl PidController {
    fn new(kp: f64, ki: f64, kd: f64, integral_max: f64) -> Self {
        PidController {
            kp, ki, kd, integral: 0.0, prev_error: 0.0,
            prev_time: Instant::now(), integral_max,
        }
    }

    fn compute(&mut self, error: f64, dt: f64) -> f64 {
        let p = self.kp * error;
        self.integral += error * dt;
        self.integral = self.integral.clamp(-self.integral_max, self.integral_max);
        let i = self.ki * self.integral;
        let derivative = if dt > 0.0 { (error - self.prev_error) / dt } else { 0.0 };
        let d = self.kd * derivative;
        self.prev_error = error;
        self.prev_time = Instant::now();
        p + i + d
    }

    fn reset(&mut self) {
        self.integral = 0.0;
        self.prev_error = 0.0;
        self.prev_time = Instant::now();
    }
}

/// Per-GPU tuning state.
struct GpuTuner {
    index: u32,
    name: String,
    circuit: String,
    target_temp_c: f64,
    min_power_w: f64,
    max_power_w: f64,
    min_core_offset_mhz: i32,
    max_core_offset_mhz: i32,
    min_mem_offset_mhz: i32,
    max_mem_offset_mhz: i32,
    current_power_w: f64,
    current_core_offset_mhz: i32,
    current_mem_offset_mhz: i32,
    pid_temp: PidController,
    temp_history: VecDeque<f64>,
    last_adjust: Instant,
    total_adjustments: u64,
    emergency_active: bool,
}

impl GpuTuner {
    fn new(
        index: u32, name: String, circuit: String,
        target_temp_c: f64, min_power_w: f64, max_power_w: f64,
        min_core: i32, max_core: i32, min_mem: i32, max_mem: i32,
    ) -> Self {
        let gains = PidGains::for_card(&name);
        GpuTuner {
            index, name, circuit, target_temp_c,
            min_power_w, max_power_w,
            min_core_offset_mhz: min_core, max_core_offset_mhz: max_core,
            min_mem_offset_mhz: min_mem, max_mem_offset_mhz: max_mem,
            current_power_w: 0.0, current_core_offset_mhz: 0, current_mem_offset_mhz: 0,
            pid_temp: PidController::new(gains.kp, gains.ki, gains.kd, 50.0),
            temp_history: VecDeque::with_capacity(10),
            last_adjust: Instant::now(),
            total_adjustments: 0,
            emergency_active: false,
        }
    }

    /// Read all GPU metrics via NVML.
    fn read_metrics(device: &Device) -> Result<GpuMetrics> {
        let temp_info = device.temperature(TemperatureSensor::Gpu)?;
        let temp = temp_info.temperature as f64;
        let power_draw = device.power_usage()? as f64 / 1000.0;
        let power_limit = device.power_management_limit()? as f64 / 1000.0;
        let clock_sm = device.clock_with_id(ClockType::Graphics, ClockId::Current)? as f64;
        let clock_mem = device.clock_with_id(ClockType::Memory, ClockId::Current)? as f64;
        let utilization = device.utilization()?.gpu as f64;

        Ok(GpuMetrics {
            index: 0,
            temp_c: temp,
            power_draw_w: power_draw,
            power_limit_w: power_limit,
            clock_sm_mhz: clock_sm,
            clock_mem_mhz: clock_mem,
            utilization_pct: utilization,
            timestamp_ns: Instant::now().elapsed().as_nanos() as u64,
        })
    }

    /// Apply all three control levers via NVML.
    fn apply_all(
        device: &Device, power_w: f64, core_offset_mhz: i32, mem_offset_mhz: i32,
    ) -> Result<()> {
        let mw = (power_w * 1000.0) as u32;
        device.set_power_management_limit(mw)?;

        device.set_clock_offsets(ClockOffset {
            kind: ClockType::Graphics,
            pstate: PerformanceState::P0,
            clock_offset_mhz: core_offset_mhz,
            min_clock_offset_mhz: 0,
            max_clock_offset_mhz: 0,
        })?;

        device.set_clock_offsets(ClockOffset {
            kind: ClockType::Memory,
            pstate: PerformanceState::P0,
            clock_offset_mhz: mem_offset_mhz,
            min_clock_offset_mhz: 0,
            max_clock_offset_mhz: 0,
        })?;

        Ok(())
    }

    /// Run one control cycle step. Returns the adjustment (if any) applied.
    fn control_step(
        &mut self, device: &Device, metrics: &GpuMetrics,
        circuit_scale: f64, // 0.0 = throttle hard, 1.0 = full boost allowed
    ) -> Result<Option<ControlAction>> {
        self.current_power_w = metrics.power_limit_w;
        self.temp_history.push_back(metrics.temp_c);
        if self.temp_history.len() > 10 { self.temp_history.pop_front(); }

        // Emergency: panic temperature
        if metrics.temp_c >= PANIC_TEMP_C {
            if !self.emergency_active {
                warn!("GPU {} ({}): PANIC temp {:.1}°C ≥ {}°C — emergency throttle", self.index, self.name, metrics.temp_c, PANIC_TEMP_C);
                self.emergency_active = true;
            }
            let action = ControlAction {
                gpu_index: self.index, gpu_name: self.name.clone(), circuit: self.circuit.clone(),
                temp_c: metrics.temp_c, power_draw_w: metrics.power_draw_w,
                current_power_w: self.current_power_w, new_power_w: self.min_power_w,
                power_delta_w: self.min_power_w - self.current_power_w,
                current_core_offset_mhz: self.current_core_offset_mhz,
                new_core_offset_mhz: self.min_core_offset_mhz,
                core_offset_delta_mhz: (self.min_core_offset_mhz - self.current_core_offset_mhz) as f64,
                current_mem_offset_mhz: self.current_mem_offset_mhz,
                new_mem_offset_mhz: self.min_mem_offset_mhz,
                mem_offset_delta_mhz: (self.min_mem_offset_mhz - self.current_mem_offset_mhz) as f64,
                pid_temp_output: 0.0, circuit_scale, emergency: true,
                reason: format!("PANIC: temp {:.1}°C ≥ {:.1}°C", metrics.temp_c, PANIC_TEMP_C),
                timestamp_ns: Instant::now().elapsed().as_nanos() as u64,
            };
            GpuTuner::apply_all(device, self.min_power_w, self.min_core_offset_mhz, self.min_mem_offset_mhz)?;
            self.current_power_w = self.min_power_w;
            self.current_core_offset_mhz = self.min_core_offset_mhz;
            self.current_mem_offset_mhz = self.min_mem_offset_mhz;
            self.last_adjust = Instant::now();
            self.total_adjustments += 1;
            return Ok(Some(action));
        }

        // Emergency recovery
        if self.emergency_active && metrics.temp_c <= RECOVERY_TEMP_C {
            info!("GPU {} ({}): recovered from emergency, temp {:.1}°C < {:.1}°C",
                  self.index, self.name, metrics.temp_c, RECOVERY_TEMP_C);
            self.emergency_active = false;
            self.pid_temp.reset();
        }

        // Thermal PID: error = target - current (positive = cool, can boost)
        let temp_error = self.target_temp_c - metrics.temp_c;

        // Deadband
        if temp_error.abs() <= DEADBAND_C && circuit_scale >= 0.95 {
            return Ok(None);
        }

        // Rate limit per GPU
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_adjust).as_millis() as u64;
        if elapsed < MIN_ADJUST_INTERVAL_MS {
            return Ok(None);
        }

        // PID compute for temperature
        let dt = now.duration_since(self.pid_temp.prev_time).as_secs_f64().max(0.001);
        let pid_output_w = self.pid_temp.compute(temp_error, dt);

        // Combine thermal PID output with circuit scale
        let effective_boost = pid_output_w * circuit_scale;

        // Compute new values
        let new_power_w = (self.current_power_w + effective_boost)
            .clamp(self.min_power_w, self.max_power_w);

        let core_delta = if effective_boost > 0.0 {
            MAX_CLOCK_STEP_MHZ
        } else if effective_boost < 0.0 {
            -MAX_CLOCK_STEP_MHZ
        } else {
            0
        };
        let new_core_offset = (self.current_core_offset_mhz + core_delta)
            .clamp(self.min_core_offset_mhz, self.max_core_offset_mhz);

        let mem_delta = if effective_boost > 0.0 {
            MAX_CLOCK_STEP_MHZ / 2
        } else if effective_boost < 0.0 {
            -MAX_CLOCK_STEP_MHZ / 2
        } else {
            0
        };
        let new_mem_offset = (self.current_mem_offset_mhz + mem_delta)
            .clamp(self.min_mem_offset_mhz, self.max_mem_offset_mhz);

        // Only apply if meaningful change
        let power_changed = (new_power_w - self.current_power_w).abs() >= MIN_POWER_DELTA_W;
        let core_changed = (new_core_offset - self.current_core_offset_mhz).abs() >= MIN_CLOCK_DELTA_MHZ;
        let mem_changed = (new_mem_offset - self.current_mem_offset_mhz).abs() >= MIN_CLOCK_DELTA_MHZ;

        if !power_changed && !core_changed && !mem_changed {
            return Ok(None);
        }

        // Apply all three levers
        GpuTuner::apply_all(device, new_power_w, new_core_offset, new_mem_offset)?;

        self.current_power_w = new_power_w;
        self.current_core_offset_mhz = new_core_offset;
        self.current_mem_offset_mhz = new_mem_offset;
        self.last_adjust = now;
        self.total_adjustments += 1;

        let direction = if effective_boost > 0.0 { "boost" } else { "throttle" };
        info!(
            "GPU {} ({}) [{}]: {} — temp {:.1}°C (err {:.2}), circuit_scale {:.2},
             power {}W→{}W, core {}→{}MHz, mem {}→{}MHz",
            self.index, self.name, self.circuit, direction,
            metrics.temp_c, temp_error, circuit_scale,
            self.current_power_w - effective_boost, new_power_w,
            self.current_core_offset_mhz - core_delta, new_core_offset,
            self.current_mem_offset_mhz - mem_delta, new_mem_offset
        );

        Ok(Some(ControlAction {
            gpu_index: self.index, gpu_name: self.name.clone(), circuit: self.circuit.clone(),
            temp_c: metrics.temp_c, power_draw_w: metrics.power_draw_w,
            current_power_w: self.current_power_w - effective_boost, new_power_w,
            power_delta_w: effective_boost,
            current_core_offset_mhz: self.current_core_offset_mhz - core_delta,
            new_core_offset_mhz: new_core_offset, core_offset_delta_mhz: core_delta as f64,
            current_mem_offset_mhz: self.current_mem_offset_mhz - mem_delta,
            new_mem_offset_mhz: new_mem_offset, mem_offset_delta_mhz: mem_delta as f64,
            pid_temp_output: effective_boost, circuit_scale, emergency: false,
            reason: format!("PID: temp {:.1}°C, err {:.2}°C, scale {:.2}",
                metrics.temp_c, temp_error, circuit_scale),
            timestamp_ns: Instant::now().elapsed().as_nanos() as u64,
        }))
    }
}

/// PID gains tuned per GPU class.
struct PidGains {
    kp: f64, ki: f64, kd: f64,
}

impl PidGains {
    fn for_card(name: &str) -> Self {
        let lower = name.to_lowercase();
        if lower.contains("3060 ti") {
            PidGains { kp: 2.0, ki: 0.1, kd: 1.0 }
        } else if lower.contains("3090") {
            PidGains { kp: 1.5, ki: 0.08, kd: 0.8 }
        } else if lower.contains("4060") {
            PidGains { kp: 2.5, ki: 0.12, kd: 1.2 }
        } else if lower.contains("5060 ti") {
            PidGains { kp: 2.0, ki: 0.1, kd: 1.0 }
        } else {
            PidGains { kp: 2.0, ki: 0.1, kd: 1.0 }
        }
    }
}

/// Per-circuit power budget state.
struct CircuitBudget {
    budget_w: f64,
    pid: PidController,
    prev_draw: f64,
}

impl CircuitBudget {
    fn new(_name: String, budget_w: f64) -> Self {
        CircuitBudget {
            budget_w,
            pid: PidController::new(0.5, 0.05, 0.2, 20.0),
            prev_draw: 0.0,
        }
    }

    /// Compute scale factor: 1.0 = under budget, < 1.0 = throttle proportionally.
    fn compute_scale(&mut self, total_draw_w: f64, dt: f64) -> f64 {
        let error = self.budget_w - total_draw_w;
        let output = self.pid.compute(error, dt);
        let scale = (1.0 + output / self.budget_w).clamp(0.1, 1.0);
        self.prev_draw = total_draw_w;
        scale
    }
}

/// GPU metrics snapshot.
#[derive(Debug, Clone, Serialize)]
struct GpuMetrics {
    index: u32,
    temp_c: f64,
    power_draw_w: f64,
    power_limit_w: f64,
    clock_sm_mhz: f64,
    clock_mem_mhz: f64,
    utilization_pct: f64,
    timestamp_ns: u64,
}

/// Control action result.
#[derive(Debug, Clone, Serialize)]
struct ControlAction {
    gpu_index: u32, gpu_name: String, circuit: String,
    temp_c: f64, power_draw_w: f64,
    current_power_w: f64, new_power_w: f64, power_delta_w: f64,
    current_core_offset_mhz: i32, new_core_offset_mhz: i32, core_offset_delta_mhz: f64,
    current_mem_offset_mhz: i32, new_mem_offset_mhz: i32, mem_offset_delta_mhz: f64,
    pid_temp_output: f64, circuit_scale: f64, emergency: bool,
    reason: String, timestamp_ns: u64,
}

/// GPU card class configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GpuClassConfig {
    target_temp_c: f64,
    min_power_w: f64, max_power_w: f64,
    min_core_offset_mhz: i32, max_core_offset_mhz: i32,
    min_mem_offset_mhz: i32, max_mem_offset_mhz: i32,
}

impl GpuClassConfig {
    fn rtx_3060ti() -> Self {
        GpuClassConfig {
            target_temp_c: 70.0, min_power_w: 90.0, max_power_w: 140.0,
            min_core_offset_mhz: -200, max_core_offset_mhz: 150,
            min_mem_offset_mhz: -400, max_mem_offset_mhz: 400,
        }
    }
    fn rtx_3090() -> Self {
        GpuClassConfig {
            target_temp_c: 75.0, min_power_w: 200.0, max_power_w: 320.0,
            min_core_offset_mhz: -200, max_core_offset_mhz: 100,
            min_mem_offset_mhz: -500, max_mem_offset_mhz: 500,
        }
    }
    fn rtx_4060() -> Self {
        GpuClassConfig {
            target_temp_c: 68.0, min_power_w: 70.0, max_power_w: 120.0,
            min_core_offset_mhz: -150, max_core_offset_mhz: 150,
            min_mem_offset_mhz: -300, max_mem_offset_mhz: 300,
        }
    }
    fn rtx_5060ti() -> Self {
        GpuClassConfig {
            target_temp_c: 72.0, min_power_w: 100.0, max_power_w: 180.0,
            min_core_offset_mhz: -200, max_core_offset_mhz: 150,
            min_mem_offset_mhz: -400, max_mem_offset_mhz: 400,
        }
    }
    fn default() -> Self {
        GpuClassConfig {
            target_temp_c: 70.0, min_power_w: 75.0, max_power_w: 200.0,
            min_core_offset_mhz: -200, max_core_offset_mhz: 150,
            min_mem_offset_mhz: -400, max_mem_offset_mhz: 400,
        }
    }

    fn from_name(name: &str) -> Self {
        let lower = name.to_lowercase();
        if lower.contains("3060 ti") { Self::rtx_3060ti() }
        else if lower.contains("3090") { Self::rtx_3090() }
        else if lower.contains("4060") { Self::rtx_4060() }
        else if lower.contains("5060 ti") { Self::rtx_5060ti() }
        else { Self::default() }
    }
}

/// Circuit assignment: GPU label → circuit name.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct CircuitAssignment {
    gpu_label: String,
    circuit: String,
}

/// CLI arguments.
#[derive(Parser, Debug)]
#[command(author, version, about = "PBO-inspired comprehensive GPU miner governor")]
struct Args {
    /// Target temperature °C (overrides per-class default)
    #[arg(long, short = 't')]
    target_temp: Option<f64>,

    /// Circuit budget W (default 1000W per circuit)
    #[arg(long, default_value_t = DEFAULT_CIRCUIT_BUDGET_W)]
    circuit_budget_w: f64,

    /// Circuit assignment JSON: [{"gpu_label":"host1-gpu0","circuit":"A"},...]
    #[arg(long)]
    circuit_map: Option<String>,

    /// GPU label → circuit mapping file (JSON)
    #[arg(long)]
    circuit_map_file: Option<String>,

    /// Dry run — read metrics and compute PID but don't apply changes
    #[arg(long)]
    dry_run: bool,

    /// Control loop interval ms (default 50)
    #[arg(long, default_value_t = CONTROL_INTERVAL_MS)]
    interval_ms: u64,

    /// Log control actions as CSV to this file
    #[arg(long)]
    log_file: Option<String>,

    /// GPU label for this host (default: hostname)
    #[arg(long)]
    gpu_label: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    info!("miner-pbo-tuner v2 starting (PBO-inspired comprehensive governor)");
    info!("control interval: {}ms, circuit budget: {}W, dry_run: {}",
          args.interval_ms, args.circuit_budget_w, args.dry_run);

    // Load circuit assignments
    let circuit_map: HashMap<String, String> = load_circuit_map(&args)?;

    // Determine this GPU's label
    let gpu_label = args.gpu_label.clone().unwrap_or_else(|| {
        hostname::get().unwrap_or_else(|_| "unknown".into())
            .to_string_lossy().to_string()
    });

    // Initialize NVML
    let nvml = Library::create(InitFlags::empty())
        .context("failed to initialize NVML — is the NVIDIA driver loaded?")?;
    let device_count = nvml.device_count()?;
    info!("NVML initialized: {} GPU(s) detected", device_count);

    if device_count == 0 {
        warn!("No NVIDIA GPUs detected — exiting");
        return Ok(());
    }

    // Build tuners for each GPU
    let mut tuners: Vec<GpuTuner> = Vec::new();
    let mut circuits: HashMap<String, CircuitBudget> = HashMap::new();

    for i in 0..device_count {
        let device = nvml.device(i as u32)?;
        let name = device.name()?;
        let class = GpuClassConfig::from_name(&name);
        let label = format!("{}-gpu{}", gpu_label, i);
        let circuit = circuit_map.get(&label)
            .or_else(|| circuit_map.get(&gpu_label))
            .cloned()
            .unwrap_or_else(|| format!("circuit-{}", i % 2));

        circuits.entry(circuit.clone())
            .or_insert_with(|| CircuitBudget::new(circuit.clone(), args.circuit_budget_w));

        let target_temp = args.target_temp.unwrap_or(class.target_temp_c);
        let tuner = GpuTuner::new(
            i, name.clone(), circuit.clone(),
            target_temp, class.min_power_w, class.max_power_w,
            class.min_core_offset_mhz, class.max_core_offset_mhz,
            class.min_mem_offset_mhz, class.max_mem_offset_mhz,
        );
        info!(
            "GPU {}: {} — circuit={}, target={:.1}°C, power {}–{}W,
               core offset {}–{}MHz, mem offset {}–{}MHz",
              i, name, circuit, target_temp,
              class.min_power_w, class.max_power_w,
              class.min_core_offset_mhz, class.max_core_offset_mhz,
              class.min_mem_offset_mhz, class.max_mem_offset_mhz,
        );
        tuners.push(tuner);
    }

    // Control loop
    let running = Arc::new(AtomicBool::new(true));
    let running_clone = running.clone();
    ctrlc::set_handler(move || { running_clone.store(false, Ordering::SeqCst); })
        .context("failed to set Ctrl-C handler")?;

    let interval = Duration::from_millis(args.interval_ms);
    let mut log_file: Option<std::fs::File> = None;
    if let Some(path) = &args.log_file {
        log_file = Some(std::fs::File::create(path).context("failed to create log file")?);
        if let Some(ref mut f) = log_file {
            use std::io::Write;
            writeln!(f, "timestamp_ns,gpu_index,gpu_name,circuit,temp_c,power_draw_w,
                 current_power_w,new_power_w,power_delta_w,
                 current_core_offset_mhz,new_core_offset_mhz,core_offset_delta_mhz,
                 current_mem_offset_mhz,new_mem_offset_mhz,mem_offset_delta_mhz,
                 pid_temp_output,circuit_scale,emergency,reason")?;
        }
    }

    info!("entering control loop (Ctrl-C to stop)");
    while running.load(Ordering::SeqCst) {
        let loop_start = Instant::now();

        // Step 1: Read all GPU metrics
        let mut all_metrics: HashMap<u32, GpuMetrics> = HashMap::new();
        for tuner in &tuners {
            let device = match nvml.device(tuner.index) {
                Ok(d) => d, Err(e) => { error!("device {}: {}", tuner.index, e); continue; }
            };
            match GpuTuner::read_metrics(&device) {
                Ok(m) => { all_metrics.insert(tuner.index, m); }
                Err(e) => error!("GPU {} metrics: {}", tuner.index, e),
            }
        }

        // Step 2: Sum per-circuit power draw
        let mut circuit_draws: HashMap<String, f64> = HashMap::new();
        for tuner in &tuners {
            if let Some(m) = all_metrics.get(&tuner.index) {
                *circuit_draws.entry(tuner.circuit.clone()).or_insert(0.0) += m.power_draw_w;
            }
        }

        // Step 3: Compute circuit scale factors
        let dt = loop_start.elapsed().as_secs_f64().max(0.001);
        let mut circuit_scales: HashMap<String, f64> = HashMap::new();
        for (name, budget) in &mut circuits {
            let draw = circuit_draws.get(name).copied().unwrap_or(0.0);
            circuit_scales.insert(name.clone(), budget.compute_scale(draw, dt));
        }

        // Step 4: Staggered — apply to ONE GPU per cycle
        let best_gpu = tuners.iter_mut()
            .filter_map(|t| {
                let m = all_metrics.get(&t.index)?;
                let scale = circuit_scales.get(&t.circuit).copied().unwrap_or(1.0);
                let temp_error = (t.target_temp_c - m.temp_c).abs();
                let scale_pressure = (1.0 - scale).abs();
                let urgency = temp_error + scale_pressure * 10.0;
                Some((urgency, t.index))
            })
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, idx)| idx);

        if let Some(target_idx) = best_gpu {
            let tuner = tuners.iter_mut().find(|t| t.index == target_idx).unwrap();
            let device = nvml.device(target_idx).map_err(|e| anyhow::anyhow!("device {}: {}", target_idx, e))?;
            let metrics = all_metrics.get(&target_idx).cloned().ok_or_else(|| anyhow::anyhow!("metrics {} not found", target_idx))?;
            let scale = circuit_scales.get(&tuner.circuit).copied().unwrap_or(1.0);

            if !args.dry_run {
                match tuner.control_step(&device, &metrics, scale) {
                    Ok(Some(action)) => {
                        if let Some(ref mut f) = log_file {
                            use std::io::Write;
                            writeln!(f, "{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},
                                 {},{},{:.2},{},{},{:.2},{:.2},{:.2},{},{}",
                                action.timestamp_ns, action.gpu_index, action.gpu_name,
                                action.circuit, action.temp_c, action.power_draw_w,
                                action.current_power_w, action.new_power_w,
                                action.power_delta_w, action.current_core_offset_mhz,
                                action.new_core_offset_mhz, action.core_offset_delta_mhz,
                                action.current_mem_offset_mhz, action.new_mem_offset_mhz,
                                action.mem_offset_delta_mhz, action.pid_temp_output,
                                action.circuit_scale, action.emergency, action.reason)?;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => error!("control step GPU {}: {}", target_idx, e),
                }
            } else {
                info!("[DRY RUN] GPU {} ({}): temp {:.1}°C, power {:.1}W, scale {:.2}",
                      target_idx, tuner.name, metrics.temp_c, metrics.power_draw_w, scale);
            }
        }

        // Sleep for remainder of interval
        let elapsed = loop_start.elapsed();
        if elapsed < interval {
            tokio::time::sleep(interval - elapsed).await;
        }
    }

    info!("miner-pbo-tuner v2 shutting down");
    Ok(())
}

/// Load circuit assignments from --circuit-map (JSON string) or --circuit-map-file.
fn load_circuit_map(args: &Args) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    if let Some(ref s) = args.circuit_map {
        let assignments: Vec<CircuitAssignment> = serde_json::from_str(s)
            .context("failed to parse --circuit-map JSON")?;
        for a in assignments { map.insert(a.gpu_label, a.circuit); }
    }
    if let Some(ref path) = args.circuit_map_file {
        let content = std::fs::read_to_string(path)
            .context("failed to read circuit map file")?;
        let assignments: Vec<CircuitAssignment> = serde_json::from_str(&content)
            .context("failed to parse circuit map file JSON")?;
        for a in assignments { map.insert(a.gpu_label, a.circuit); }
    }
    Ok(map)
}
