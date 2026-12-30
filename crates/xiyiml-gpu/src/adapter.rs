//! Vulkan hardware selection and compute-only resource requirements.
use super::{Gpu, Result, backend, invalid};

/// Driver declarations before a logical device has been opened. Optional
/// precision flags refer to shader arithmetic, not cooperative matrix support.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VulkanProfile {
    pub name: String,
    pub vendor_id: u32,
    pub discrete: bool,
    pub shader_f16: bool,
    pub shader_f64: bool,
    /// Device limit for one storage binding, in bytes. The runtime may
    /// request a smaller limit when creating the logical device.
    pub max_storage_binding_bytes: u64,
    /// The first insufficient compute limit. None does not guarantee
    /// successful shader compilation or enough memory for a given model.
    pub compute_limit_error: Option<String>,
}

impl VulkanProfile {
    fn query(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let features = adapter.features();
        let limits = adapter.limits();
        Self {
            name: info.name,
            vendor_id: info.vendor,
            discrete: info.device_type == wgpu::DeviceType::DiscreteGpu,
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            shader_f64: features.contains(wgpu::Features::SHADER_F64),
            max_storage_binding_bytes: limits.max_storage_buffer_binding_size,
            compute_limit_error: compute_limits(&limits).err().map(|e| e.to_string()),
        }
    }
}

pub(super) fn compute_limits(caps: &wgpu::Limits) -> Result<wgpu::Limits> {
    // Do not require desktop texture, render-target or vertex-stage limits
    // from a compute-only device. Keep the limits used by our compiled
    // pipelines and by the flat 65535-wide dispatch grids.
    let mut requested = wgpu::Limits::default().or_worse_values_from(caps);
    for (name, actual, required) in [
        (
            "workgroup invocations",
            caps.max_compute_invocations_per_workgroup,
            256,
        ),
        ("workgroup size X", caps.max_compute_workgroup_size_x, 256),
        ("workgroup size Y", caps.max_compute_workgroup_size_y, 16),
        (
            "workgroup bytes",
            caps.max_compute_workgroup_storage_size,
            16 * 1024,
        ),
        (
            "workgroups per dimension",
            caps.max_compute_workgroups_per_dimension,
            65535,
        ),
        (
            "storage buffers per shader",
            caps.max_storage_buffers_per_shader_stage,
            8,
        ),
    ] {
        if actual < required {
            return Err(invalid(format!(
                "Vulkan {name}: driver supports {actual}, need {required}"
            )));
        }
    }
    requested.max_compute_workgroup_storage_size = match caps.max_compute_workgroup_storage_size {
        32768.. => 32 * 1024,
        24576.. => 24 * 1024,
        _ => 16 * 1024,
    };
    Ok(requested)
}

impl Gpu {
    /// Prefer a discrete GPU. Software Vulkan adapters are never selected.
    pub fn new() -> Result<Self> {
        Self::matching("")
    }

    pub(super) fn adapters() -> Result<Vec<wgpu::Adapter>> {
        use wgpu::DeviceType;
        if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
            return Err(invalid("Vulkan unavailable on this platform"));
        }
        let instance = wgpu::Instance::default();
        let mut devices: Vec<_> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
                .into_iter()
                .filter(|a| {
                    matches!(
                        a.get_info().device_type,
                        DeviceType::DiscreteGpu | DeviceType::IntegratedGpu
                    )
                })
                .collect();
        devices.sort_by_key(|a| a.get_info().device_type != DeviceType::DiscreteGpu);
        Ok(devices)
    }

    /// Inspect Vulkan hardware without creating a logical device or compiling kernels.
    /// Entries have the same ordering as [Self::available_devices].
    pub fn adapter_profiles() -> Result<Vec<VulkanProfile>> {
        Ok(Self::adapters()?.iter().map(VulkanProfile::query).collect())
    }

    /// List Vulkan hardware in selection order without compiling kernels.
    /// A listed driver can still fail device or pipeline initialization.
    pub fn available_devices() -> Result<Vec<String>> {
        Ok(Self::adapter_profiles()?
            .into_iter()
            .map(|p| p.name)
            .collect())
    }

    /// Initialize the first compatible Vulkan GPU matching a name substring.
    pub fn matching(name: &str) -> Result<Self> {
        let name = name.to_lowercase();
        Self::choose(|p| p.name.to_lowercase().contains(&name), &name)
    }

    /// Open the first device matching the requested capabilities, trying
    /// subsequent matches if initialization fails. There is no CPU fallback.
    ///
    /// `Gpu::select_adapter(|p| p.shader_f64)` selects a native F64 adapter.
    pub fn select_adapter(accept: impl FnMut(&VulkanProfile) -> bool) -> Result<Self> {
        Self::choose(accept, "requested capabilities")
    }

    fn choose(mut accept: impl FnMut(&VulkanProfile) -> bool, description: &str) -> Result<Self> {
        let mut errors = Vec::new();
        for adapter in Self::adapters()? {
            let profile = VulkanProfile::query(&adapter);
            if !accept(&profile) {
                continue;
            }
            match Self::open(adapter) {
                Ok(gpu) => return Ok(gpu),
                Err(error) => errors.push(format!("{} ({error})", profile.name)),
            }
        }
        if errors.is_empty() {
            Err(invalid(format!("no matching Vulkan GPU ({description:?})")))
        } else {
            Err(backend(errors.join(", ")))
        }
    }

    /// Does this logical device enable native shader double precision?
    pub fn supports_f64(&self) -> bool {
        self.0
            .device
            .features()
            .contains(wgpu::Features::SHADER_F64)
    }

    pub(super) fn open(adapter: wgpu::Adapter) -> Result<Self> {
        Self::open_with_features(
            adapter,
            wgpu::Features::SHADER_F16
                | wgpu::Features::SHADER_F64
                | wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                | wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_limits_allow_reduced_graphics_caps_but_require_kernel_capacity() {
        let mut caps = wgpu::Limits {
            max_texture_dimension_2d: 4096,
            max_color_attachments: 4,
            max_uniform_buffer_binding_size: 16384,
            max_storage_buffers_in_vertex_stage: 0,
            ..Default::default()
        };
        for (available, requested) in [(16384, 16384), (28672, 24576), (65536, 32768)] {
            caps.max_compute_workgroup_storage_size = available;
            let limits = compute_limits(&caps).unwrap();
            assert!(limits.check_limits(&caps));
            assert_eq!(limits.max_compute_workgroup_storage_size, requested);
        }
        caps.max_compute_invocations_per_workgroup = 128;
        assert!(
            compute_limits(&caps)
                .unwrap_err()
                .to_string()
                .contains("128")
        );
        caps.max_compute_invocations_per_workgroup = 256;
        caps.max_storage_buffers_per_shader_stage = 4;
        assert!(compute_limits(&caps).is_err());
    }
}
