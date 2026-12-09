def build_model(cfg_model):

    from .registry import MODULE_BUILD_FUNCS

    assert cfg_model.modelname in MODULE_BUILD_FUNCS._module_dict
    build_func = MODULE_BUILD_FUNCS.get(cfg_model.modelname)
    model = build_func(cfg_model)
    return model
