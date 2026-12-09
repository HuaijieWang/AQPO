train = dict(

    output_dir="./output",

    init_checkpoint="",

    max_iter=90000,

    amp=dict(enabled=False),

    ddp=dict(
        broadcast_buffers=False,
        find_unused_parameters=True,
        fp16_compression=False,
    ),

    clip_grad=dict(
        enabled=False,
        params=dict(
            max_norm=0.1,
            norm_type=2,
        ),
    ),

    fast_dev_run=dict(enabled=False),


    checkpointer=dict(period=5000, max_to_keep=100),

    eval_period=5000,

    log_period=20,

    model_ema=dict(
        enabled=False,
        decay=0.999,
        device="",
        use_ema_weights_for_eval_only=False,
    ),

    device="cuda",

)
