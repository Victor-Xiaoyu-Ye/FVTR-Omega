"""Lazy model factory; dataset and I/O tools do not import model dependencies."""


def build_model(config):
    name = config.get("name", "fastvithd_omega")
    if name == "fastvithd_omega":
        from .hybrid import FastViTHDOmega

        return FastViTHDOmega(config)
    if name == "omega_reference":
        from .omega_reference import OmegaReference

        return OmegaReference(config)
    if name == "omega_token_control":
        from .omega_token_control import OmegaTokenControl

        return OmegaTokenControl(config)
    raise ValueError(f"Unknown model: {name}")
