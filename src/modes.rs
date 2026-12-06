use clap::ValueEnum;
use ui::GpuPreference;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[repr(u32)]
pub enum LightingMode {
    Albedo = 0,
    #[value(alias = "diffuse")]
    DiffuseOnly = 1,
    Shadowed = 2,
    ShadowDebug = 3,
}

impl LightingMode {
    pub fn has_shadows(self) -> bool {
        matches!(self, Self::Shadowed | Self::ShadowDebug)
    }

    pub fn next(self) -> Self {
        match self {
            Self::Albedo => Self::DiffuseOnly,
            Self::DiffuseOnly => Self::Shadowed,
            Self::Shadowed => Self::ShadowDebug,
            Self::ShadowDebug => Self::Albedo,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RendererMode {
    Sprite,
    Scatter,
    #[value(name = "3d")]
    Mesh3d,
    #[value(name = "impostor")]
    Impostor3d,
}

impl RendererMode {
    pub fn is_3d(self) -> bool {
        matches!(self, Self::Mesh3d | Self::Impostor3d)
    }

    pub fn has_free_yaw(self) -> bool {
        matches!(self, Self::Scatter | Self::Mesh3d | Self::Impostor3d)
    }

    pub fn next(self) -> Self {
        match self {
            Self::Sprite => Self::Scatter,
            Self::Scatter => Self::Mesh3d,
            Self::Mesh3d => Self::Impostor3d,
            Self::Impostor3d => Self::Sprite,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sprite => "sprite",
            Self::Scatter => "scatter",
            Self::Mesh3d => "3d",
            Self::Impostor3d => "impostor",
        }
    }

    pub fn preferred_gpu(self) -> GpuPreference {
        match self {
            Self::Mesh3d => GpuPreference::Discrete,
            Self::Sprite | Self::Scatter | Self::Impostor3d => GpuPreference::Integrated,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Shadow3dMode {
    Map,
    Caster,
    Proj,
    Both,
}

impl Shadow3dMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Map => Self::Caster,
            Self::Caster => Self::Proj,
            Self::Proj => Self::Both,
            Self::Both => Self::Map,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::Caster => "caster",
            Self::Proj => "proj",
            Self::Both => "both",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ImpostorShadingMode {
    Mesh = 0,
    Proj = 1,
    ProjChecked = 2,
    ProjCheckDebug = 4,
}

impl ImpostorShadingMode {
    pub fn next(self) -> Self {
        match self {
            Self::Mesh => Self::ProjChecked,
            Self::ProjChecked => Self::Proj,
            Self::Proj => Self::ProjCheckDebug,
            Self::ProjCheckDebug => Self::Mesh,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Proj => "proj",
            Self::ProjChecked => "proj-checked",
            Self::ProjCheckDebug => "proj-check-debug",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_mode_parse_and_cycle() {
        assert_eq!(RendererMode::from_str("sprite", false).unwrap(), RendererMode::Sprite);
        assert_eq!(RendererMode::from_str("scatter", false).unwrap(), RendererMode::Scatter);
        assert_eq!(RendererMode::from_str("3d", false).unwrap(), RendererMode::Mesh3d);
        assert_eq!(RendererMode::from_str("impostor", false).unwrap(), RendererMode::Impostor3d);
        assert_eq!(RendererMode::Sprite.next(), RendererMode::Scatter);
        assert_eq!(RendererMode::Scatter.next(), RendererMode::Mesh3d);
        assert_eq!(RendererMode::Mesh3d.next(), RendererMode::Impostor3d);
        assert_eq!(RendererMode::Impostor3d.next(), RendererMode::Sprite);
    }

    #[test]
    fn renderer_preferred_gpu_routing() {
        use vulkano::device::physical::PhysicalDeviceType;
        assert_eq!(RendererMode::Mesh3d.preferred_gpu(), GpuPreference::Discrete);
        assert_eq!(RendererMode::Sprite.preferred_gpu(), GpuPreference::Integrated);
        assert_eq!(RendererMode::Scatter.preferred_gpu(), GpuPreference::Integrated);
        assert_eq!(RendererMode::Impostor3d.preferred_gpu(), GpuPreference::Integrated);

        assert!(
            GpuPreference::Discrete.priority(PhysicalDeviceType::DiscreteGpu)
                < GpuPreference::Discrete.priority(PhysicalDeviceType::IntegratedGpu)
        );
        assert!(
            GpuPreference::Integrated.priority(PhysicalDeviceType::IntegratedGpu)
                < GpuPreference::Integrated.priority(PhysicalDeviceType::DiscreteGpu)
        );
        assert!(GpuPreference::Discrete.priority(PhysicalDeviceType::Cpu).is_none());
        assert!(GpuPreference::Integrated.priority(PhysicalDeviceType::VirtualGpu).is_none());
    }
}
