"""Attach Perforated Backpropagation (PB) dendrites to chosen LoRA A/B layers.

The settings follow the configuration that already ran in your notebook (perforatedai 4.0.2 +
perforatedbp 4.0.1), with checkpoint saving reduced to try to cut the ~200 s report call.
Importing perforatedai turns PB on automatically when perforatedbp is installed and licensed,
so this file is imported ONLY for PB runs; plain-LoRA runs never touch the library.
"""


def pb_target_ids(lora_paths, pb_on="A", pb_sublayers=None, pb_blocks=None):
    """Module ids PAI should wrap, e.g. '.transformer.h.3.attn.c_attn.A'."""
    ids = []
    for path in lora_paths:                                 # 'transformer.h.3.attn.c_attn'
        block = int(path.split(".")[2])
        sub = ".".join(path.split(".")[3:])                 # 'attn.c_attn'
        if pb_blocks is not None and block not in pb_blocks:
            continue
        if pb_sublayers is not None and sub not in pb_sublayers:
            continue
        ids += [f".{path}.{x}" for x in pb_on]              # 'A', 'B' or both
    return ids


def setup_pb(model, target_ids, save_name, switch="history", patience=3, first_n=5, n=5, p=2,
             corr_batches=50, dendrite_lr_mult=None, require_pb=True, max_dendrites=3, force_gd=False):
    from perforatedai import globals_perforatedai as GPA
    from perforatedai import utils_perforatedai as UPA

    if force_gd:
        # Control: the SAME dendrite architecture trained by ordinary gradient descent (PAI's
        # open-source dendrites), even when the licensed perforatedbp package is installed.
        GPA.pc.set_perforated_backpropagation(False)
        assert not GPA.pc.get_perforated_backpropagation(), "could not switch PB off for the GD control"
    else:
        # require_pb=False is only for offline smoke tests with the open-source (GD) dendrites.
        assert GPA.pc.get_perforated_backpropagation() or not require_pb, (
            "PB is off: check perforatedbp is installed and PAIEMAIL / PAITOKEN are set")

    # Every other module that owns parameters is 'tracked' (accounted for, no dendrites).
    track_ids = ["." + name for name, m in model.named_modules()
                 if name and any(True for _ in m.parameters(recurse=False))
                 and "." + name not in target_ids]

    # Clear type/name based rules so ONLY our explicit ids get dendrites.
    GPA.pc.set_modules_to_perforate([])
    GPA.pc.set_module_names_to_perforate([])
    GPA.pc.set_modules_to_track([])
    GPA.pc.set_module_names_to_track([])
    GPA.pc.set_module_ids_to_perforate(target_ids)
    GPA.pc.set_module_ids_to_track(track_ids)

    # A and B outputs are [batch, seq, features]: average batch & seq, features are the neurons.
    GPA.pc.set_output_dimensions([-1, -1, 0])
    GPA.pc.set_configuration_confirmed(True)
    GPA.pc.set_unwrapped_modules_confirmed(True)            # don't stop and wait for Enter

    if switch == "history":
        # Original PB procedure (PAI default): train LoRA until validation loss stops improving
        # for `patience` rounds, reload the best model, then add dendrites. PB itself decides
        # when the dendrite phase is done, and stops when a new dendrite no longer helps.
        GPA.pc.set_switch_mode(GPA.pc.DOING_HISTORY)
        GPA.pc.set_n_epochs_to_switch(patience)
    else:
        # Fixed schedule (what the old notebook used): switch after a set number of rounds.
        GPA.pc.set_switch_mode(GPA.pc.DOING_FIXED_SWITCH)
        GPA.pc.set_first_fixed_switch_num(first_n)
        GPA.pc.set_n_fixed_switch_num(n)
        GPA.pc.set_p_fixed_switch_num(p)
    GPA.pc.set_testing_dendrite_capacity(False)
    GPA.pc.set_max_dendrites(max_dendrites)                 # PAI ends training at this many
    GPA.pc.set_initial_correlation_batches(corr_batches)

    # Speed fix attempt: by default every report call also writes 'latest' (+ '_pai' copies) of
    # the FULL model (~0.5 GB each, incl. frozen GPT-2). best_model is still saved because PAI
    # reloads it at phase switches.
    for setter, value in [("set_test_saves", False), ("set_pai_saves", False)]:
        try:
            getattr(GPA.pc, setter)(value)
        except Exception as e:                              # keep running if a name differs
            print(f"[pb_setup] {setter} not applied: {e}")

    if dendrite_lr_mult is not None:
        GPA.pc.set_dendrite_lr_multiplier(dendrite_lr_mult)

    model = UPA.perforate_model(model, save_name=save_name, maximizing_score=False,
                                making_graphs=False)
    if force_gd:                                            # perforate_model must not have re-enabled it
        assert not GPA.pc.get_perforated_backpropagation(), "PB re-enabled itself during perforate_model"
    return model


def make_pb_optimizer(model, lr, dendrite_lr_mult=None):
    """AdamW over trainable params, registered with the PAI tracker (it must see each new one)."""
    import torch
    from perforatedai import globals_perforatedai as GPA
    from perforatedai import utils_perforatedai as UPA
    params = [p for p in model.parameters() if p.requires_grad]
    if dendrite_lr_mult is not None:
        # an experiment that tests the dendrite LR must not silently fall back to one LR for everything
        assert hasattr(UPA, "get_parameter_groups"), "this PAI version has no get_parameter_groups"
        opt = torch.optim.AdamW(UPA.get_parameter_groups(params, lr), lr=lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    GPA.pai_tracker.set_optimizer_instance(opt)
    return opt


def opt_groups(opt):
    """What the optimizer actually holds: [(number of tensors, number of values, lr), ...] per group."""
    return [(len(g["params"]), int(sum(p.numel() for p in g["params"])), g["lr"]) for g in opt.param_groups]


def tracker_state():
    from perforatedai import globals_perforatedai as GPA
    mv = GPA.pai_tracker.member_vars
    return mv["mode"], int(mv.get("num_dendrites_integrated", 0))


def report(val_loss, model):
    from perforatedai import globals_perforatedai as GPA
    return GPA.pai_tracker.add_validation_score(val_loss, model)
