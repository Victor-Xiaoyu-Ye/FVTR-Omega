"""Lazy model factory; dataset and I/O tools do not import model dependencies."""


def build_model(config):
    name = config.get("name", "fastvithd_omega")
    if name == "fastvithd_omega":
        if config.get("extensions", {}).get("enabled", False):
            from .research import ResearchFastViTHDOmega

            return ResearchFastViTHDOmega(config)
        from .hybrid import FastViTHDOmega

        return FastViTHDOmega(config)
    raise ValueError(f"Unknown model: {name}")
