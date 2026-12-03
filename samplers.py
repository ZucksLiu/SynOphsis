"""ODE (Euler / Heun) and SDE (Euler-Maruyama) samplers for SynOphsis, with joint 2D tokens and inpainting."""
import torch
import numpy as np


def expand_t_like_x(t, x_cur):
    """Function to reshape time t to broadcastable dimension of x
    Args:
      t: [batch_dim,], time vector
      x: [batch_dim,...], data point
    """
    dims = [1] * (len(x_cur.size()) - 1)
    t = t.view(t.size(0), *dims)
    return t


def build_meta_y_null(y, num_classes):
    y_null = y.clone()

    # Align with CompositeLabelEmbedder.token_drop:
    # set all discrete dimensions (0~6) to their dedicated null slot (index = dim).
    # dims = [num_classes, 3, 5, 4, 4, 5, 3]
    null_discrete = (num_classes, 3, 5, 4, 4, 5, 3)
    n_discrete = min(y_null.shape[1], len(null_discrete))
    for i in range(n_discrete):
        y_null[:, i] = null_discrete[i]

    # continuous/meta-float dimensions (e.g., crop_info at 7:) are kept unchanged.
    return y_null


def get_score_from_velocity(vt, xt, t, path_type="linear"):
    """Wrapper function: transfrom velocity prediction model to score
    Args:
        velocity: [batch_dim, ...] shaped tensor; velocity model output
        x: [batch_dim, ...] shaped tensor; x_t data point
        t: [batch_dim,] time tensor
    """
    t = expand_t_like_x(t, xt)
    if path_type == "linear":
        alpha_t, d_alpha_t = 1 - t, torch.ones_like(xt, device=xt.device) * -1
        sigma_t, d_sigma_t = t, torch.ones_like(xt, device=xt.device)
    elif path_type == "cosine":
        alpha_t = torch.cos(t * np.pi / 2)
        sigma_t = torch.sin(t * np.pi / 2)
        d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
        d_sigma_t = np.pi / 2 * torch.cos(t * np.pi / 2)
    else:
        raise NotImplementedError

    mean = xt
    reverse_alpha_ratio = alpha_t / d_alpha_t
    var = sigma_t**2 - reverse_alpha_ratio * d_sigma_t * sigma_t
    score = (reverse_alpha_ratio * vt - mean) / var

    return score


def compute_diffusion(t_cur):
    return 2 * t_cur


def _split_model_outputs(model_out):
    """
    Expect model(...) returns:
      - tuple/list: (main_pred, paired_2d_pred)
      - or legacy single output
    """
    if isinstance(model_out, (tuple, list)):
        main_pred = model_out[0]
        paired_2d_pred = model_out[1] if len(model_out) > 1 else None
    else:
        main_pred = model_out
        paired_2d_pred = None
    return main_pred, paired_2d_pred


def _select_cfg_paired_branch(paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high):
    if paired_2d_out is None:
        return None

    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        paired_2d_cond, paired_2d_uncond = paired_2d_out.chunk(2)
        paired_2d_out = paired_2d_uncond + cfg_scale * (paired_2d_cond - paired_2d_uncond)

    return paired_2d_out


def _prepare_joint_state_kwargs(
    paired_2d_cur,
    paired_2d_mods,
    paired_2d_missing_mask,
    cfg_scale,
    t_cur,
    guidance_low,
    guidance_high,
    null_mod_id,
):
    if paired_2d_cur is None:
        return None, None, None

    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        cond_imgs = [torch.cat([paired_2d_cur, paired_2d_cur], dim=0)]

        if paired_2d_mods is not None:
            null_mods = torch.full_like(paired_2d_mods, fill_value=null_mod_id)
            cond_mods = [torch.cat([paired_2d_mods, null_mods], dim=0)]
        else:
            cond_mods = None

        if paired_2d_missing_mask is not None:
            cond_missing_mask = [torch.cat([paired_2d_missing_mask, paired_2d_missing_mask], dim=0)]
        else:
            cond_missing_mask = None
    else:
        cond_imgs = [paired_2d_cur]
        cond_mods = [paired_2d_mods] if paired_2d_mods is not None else None
        cond_missing_mask = [paired_2d_missing_mask] if paired_2d_missing_mask is not None else None

    return cond_imgs, cond_mods, cond_missing_mask


def euler_sampler(
    args,
    model,
    latents,
    y,
    masks=None,
    context=None,
    context_null=None,
    num_steps=20,
    heun=False,
    cfg_scale=1.0,
    guidance_low=0.0,
    guidance_high=1.0,
    path_type="linear",  # not used, just for compatability
    paired_2d_init=None,
    paired_2d_mods=None,
    paired_2d_missing_mask=None,
):
    # setup conditioning
    if cfg_scale > 1.0:
        if getattr(args, "cfg_target", "all") == "text":
            # Guide on the prompt alone: the unconditional branch keeps the metadata labels.
            y_null = y
        else:
            y_null = build_meta_y_null(y, args.num_classes)

        if context is not None and context_null is None:
            # The null text the model was trained with is the encoding of "", not zeros;
            # callers should pass context_null.
            context_null = torch.zeros_like(context)

    _dtype = latents.dtype
    t_steps = torch.linspace(1, 0, num_steps + 1, dtype=torch.float64)
    x_next = latents.to(torch.float64)
    paired_2d_next = paired_2d_init.to(torch.float64) if paired_2d_init is not None else None
    device = x_next.device
    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            paired_2d_cur = paired_2d_next
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                model_input = torch.cat([x_cur] * 2, dim=0)
                y_cur = torch.cat([y, y_null], dim=0)
                if masks is not None:
                    mask_input = torch.cat([masks] * 2, dim=0)
                else:
                    mask_input = None
                context_input = torch.cat([context, context_null], dim=0) if context is not None else None
            else:
                model_input = x_cur
                y_cur = y
                mask_input = masks
                context_input = context

            cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                paired_2d_cur,
                paired_2d_mods,
                paired_2d_missing_mask,
                cfg_scale,
                t_cur,
                guidance_low,
                guidance_high,
                args.num_classes - 1,
            )

            kwargs = dict(
                y=y_cur,
                masks=mask_input,
                context=context_input,
                cond_imgs=cond_imgs_input,
                cond_mods=cond_mods_input,
                cond_missing_mask=cond_missing_input,
            )
            time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur

            model_out = model(
                model_input.to(dtype=_dtype),
                time_input.to(dtype=_dtype),
                **kwargs,
            )
            d_cur, paired_2d_out = _split_model_outputs(model_out)
            d_cur = d_cur.to(torch.float64)

            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

            paired_2d_vel = _select_cfg_paired_branch(
                paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
            )

            x_next = x_cur + (t_next - t_cur) * d_cur

            if paired_2d_vel is not None and paired_2d_cur is not None:
                paired_2d_vel = paired_2d_vel.to(torch.float64)
                paired_2d_next = paired_2d_cur + (t_next - t_cur) * paired_2d_vel
            else:
                paired_2d_next = None

            if heun and (i < num_steps - 1):
                if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                    model_input = torch.cat([x_next] * 2, dim=0)
                    y_cur = torch.cat([y, y_null], dim=0)
                    if masks is not None:
                        mask_input = torch.cat([masks] * 2, dim=0)
                    else:
                        mask_input = None
                    context_input = torch.cat([context, context_null], dim=0) if context is not None else None
                else:
                    model_input = x_next
                    y_cur = y
                    mask_input = masks
                    context_input = context

                cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                    paired_2d_next,
                    paired_2d_mods,
                    paired_2d_missing_mask,
                    cfg_scale,
                    t_next,
                    guidance_low,
                    guidance_high,
                    args.num_classes - 1,
                )

                kwargs = dict(
                    y=y_cur,
                    masks=mask_input,
                    context=context_input,
                    cond_imgs=cond_imgs_input,
                    cond_mods=cond_mods_input,
                    cond_missing_mask=cond_missing_input,
                )
                time_input = torch.ones(model_input.size(0), device=model_input.device, dtype=torch.float64) * t_next

                model_out = model(
                    model_input.to(dtype=_dtype),
                    time_input.to(dtype=_dtype),
                    **kwargs,
                )
                d_prime, paired_2d_prime = _split_model_outputs(model_out)
                d_prime = d_prime.to(torch.float64)

                if cfg_scale > 1.0 and t_next <= guidance_high and t_next >= guidance_low:
                    d_prime_cond, d_prime_uncond = d_prime.chunk(2)
                    d_prime = d_prime_uncond + cfg_scale * (d_prime_cond - d_prime_uncond)

                paired_2d_prime_vel = _select_cfg_paired_branch(
                    paired_2d_prime, cfg_scale, t_next, guidance_low, guidance_high
                )

                x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

                if paired_2d_vel is not None and paired_2d_prime_vel is not None and paired_2d_cur is not None:
                    paired_2d_prime_vel = paired_2d_prime_vel.to(torch.float64)
                    paired_2d_next = paired_2d_cur + (t_next - t_cur) * (0.5 * paired_2d_vel + 0.5 * paired_2d_prime_vel)
                else:
                    paired_2d_next = None

    return x_next, paired_2d_next


def euler_maruyama_sampler(
    args,
    model,
    latents,
    y,
    masks=None,
    context=None,
    context_null=None,
    num_steps=20,
    heun=False,  # not used, just for compatability
    cfg_scale=1.0,
    guidance_low=0.0,
    guidance_high=1.0,
    path_type="linear",
    paired_2d_init=None,
    paired_2d_mods=None,
    paired_2d_missing_mask=None,
):
    # setup conditioning
    if cfg_scale > 1.0:
        if getattr(args, "cfg_target", "all") == "text":
            # Guide on the prompt alone: the unconditional branch keeps the metadata labels.
            y_null = y
        else:
            y_null = build_meta_y_null(y, args.num_classes)

        if context is not None and context_null is None:
            # The null text the model was trained with is the encoding of "", not zeros;
            # callers should pass context_null.
            context_null = torch.zeros_like(context)

    _dtype = latents.dtype

    t_steps = torch.linspace(1.0, 0.04, num_steps, dtype=torch.float64)
    t_steps = torch.cat([t_steps, torch.tensor([0.0], dtype=torch.float64)])
    x_next = latents.to(torch.float64)
    paired_2d_next = paired_2d_init.to(torch.float64) if paired_2d_init is not None else None
    device = x_next.device

    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-2], t_steps[1:-1])):
            dt = t_next - t_cur
            x_cur = x_next
            paired_2d_cur = paired_2d_next
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                model_input = torch.cat([x_cur] * 2, dim=0)
                y_cur = torch.cat([y, y_null], dim=0)
                if masks is not None:
                    mask_input = torch.cat([masks] * 2, dim=0)
                else:
                    mask_input = None
                context_input = torch.cat([context, context_null], dim=0) if context is not None else None
            else:
                model_input = x_cur
                y_cur = y
                mask_input = masks
                context_input = context

            cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                paired_2d_cur,
                paired_2d_mods,
                paired_2d_missing_mask,
                cfg_scale,
                t_cur,
                guidance_low,
                guidance_high,
                args.num_classes - 1,
            )

            kwargs = dict(
                y=y_cur,
                masks=mask_input,
                context=context_input,
                cond_imgs=cond_imgs_input,
                cond_mods=cond_mods_input,
                cond_missing_mask=cond_missing_input,
            )
            time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur
            diffusion = compute_diffusion(t_cur)
            eps_i = torch.randn_like(x_cur).to(device)
            deps = eps_i * torch.sqrt(torch.abs(dt))

            model_out = model(
                model_input.to(dtype=_dtype),
                time_input.to(dtype=_dtype),
                **kwargs,
            )
            v_cur, paired_2d_out = _split_model_outputs(model_out)
            v_cur = v_cur.to(torch.float64)

            s_cur = get_score_from_velocity(v_cur, model_input, time_input, path_type=path_type)
            d_cur = v_cur - 0.5 * diffusion * s_cur
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

            x_next = x_cur + d_cur * dt + torch.sqrt(diffusion) * deps

            paired_2d_v = _select_cfg_paired_branch(
                paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
            )

            if paired_2d_v is not None and paired_2d_cur is not None:
                paired_2d_v = paired_2d_v.to(torch.float64)
                paired_2d_time = torch.ones(paired_2d_cur.size(0), device=device, dtype=torch.float64) * t_cur
                paired_2d_score = get_score_from_velocity(
                    paired_2d_v, paired_2d_cur, paired_2d_time, path_type=path_type
                )
                paired_2d_drift = paired_2d_v - 0.5 * diffusion * paired_2d_score
                paired_2d_eps = torch.randn_like(paired_2d_cur).to(device)
                paired_2d_deps = paired_2d_eps * torch.sqrt(torch.abs(dt))
                paired_2d_next = paired_2d_cur + paired_2d_drift * dt + torch.sqrt(diffusion) * paired_2d_deps
            else:
                paired_2d_next = None

    # last step
    t_cur, t_next = t_steps[-2], t_steps[-1]
    dt = t_next - t_cur
    x_cur = x_next

    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        model_input = torch.cat([x_cur] * 2, dim=0)
        y_cur = torch.cat([y, y_null], dim=0)
        if masks is not None:
            mask_input = torch.cat([masks] * 2, dim=0)
        else:
            mask_input = None
        context_input = torch.cat([context, context_null], dim=0) if context is not None else None
    else:
        model_input = x_cur
        y_cur = y
        mask_input = masks
        context_input = context

    paired_2d_cur = paired_2d_next

    cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
        paired_2d_cur,
        paired_2d_mods,
        paired_2d_missing_mask,
        cfg_scale,
        t_cur,
        guidance_low,
        guidance_high,
        args.num_classes - 1,
    )

    kwargs = dict(
        y=y_cur,
        masks=mask_input,
        context=context_input,
        cond_imgs=cond_imgs_input,
        cond_mods=cond_mods_input,
        cond_missing_mask=cond_missing_input,
    )
    time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur

    model_out = model(
        model_input.to(dtype=_dtype),
        time_input.to(dtype=_dtype),
        **kwargs,
    )
    v_cur, paired_2d_out = _split_model_outputs(model_out)
    v_cur = v_cur.to(torch.float64)

    s_cur = get_score_from_velocity(v_cur, model_input, time_input, path_type=path_type)
    diffusion = compute_diffusion(t_cur)
    d_cur = v_cur - 0.5 * diffusion * s_cur
    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        d_cur_cond, d_cur_uncond = d_cur.chunk(2)
        d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

    mean_x = x_cur + dt * d_cur

    paired_2d_v = _select_cfg_paired_branch(
        paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
    )

    last_pred_main = d_cur.detach().to(torch.float32)
    last_pred_paired_2d = (
        paired_2d_v.detach().to(torch.float32)
        if paired_2d_v is not None else None
    )

    if paired_2d_v is not None and paired_2d_cur is not None:
        paired_2d_v = paired_2d_v.to(torch.float64)
        paired_2d_time = torch.ones(paired_2d_cur.size(0), device=device, dtype=torch.float64) * t_cur
        paired_2d_score = get_score_from_velocity(
            paired_2d_v, paired_2d_cur, paired_2d_time, path_type=path_type
        )
        paired_2d_drift = paired_2d_v - 0.5 * diffusion * paired_2d_score
        paired_2d_eps = torch.randn_like(paired_2d_cur).to(device)
        paired_2d_deps = paired_2d_eps * torch.sqrt(torch.abs(dt))
        paired_2d_next = paired_2d_cur + paired_2d_drift * dt + torch.sqrt(diffusion) * paired_2d_deps
    else:
        paired_2d_next = None

    return mean_x, paired_2d_next


def _apply_paired_2d_inpaint(paired_2d_pred, z_true_paired_2d, paired_2d_keep_mask):
    if paired_2d_pred is None or z_true_paired_2d is None or paired_2d_keep_mask is None:
        return paired_2d_pred
    return (
        paired_2d_pred * (1.0 - paired_2d_keep_mask.to(paired_2d_pred.dtype)) +
        z_true_paired_2d.to(paired_2d_pred.dtype) * paired_2d_keep_mask.to(paired_2d_pred.dtype)
    )

def inpainting_euler_sampler(
    args,
    model,
    latents,
    y,
    masks=None,
    context=None,
    context_null=None,
    num_steps=20,
    heun=False,
    cfg_scale=1.0,
    guidance_low=0.0,
    guidance_high=1.0,
    path_type="linear",
    z_true=None,
    clean_idx=None,
    paired_2d_init=None,
    paired_2d_mods=None,
    paired_2d_missing_mask=None,
    z_true_paired_2d=None,
    paired_2d_keep_mask=None,
):
    if cfg_scale > 1.0:
        if getattr(args, "cfg_target", "all") == "text":
            # Guide on the prompt alone: the unconditional branch keeps the metadata labels.
            y_null = y
        else:
            y_null = build_meta_y_null(y, args.num_classes)

        if context is not None and context_null is None:
            # The null text the model was trained with is the encoding of "", not zeros;
            # callers should pass context_null.
            context_null = torch.zeros_like(context)

    _dtype = latents.dtype
    t_steps = torch.linspace(1, 0, num_steps + 1, dtype=torch.float64)
    do_inpainting = (z_true is not None) and (clean_idx is not None) and (len(clean_idx) > 0)

    if do_inpainting:
        latents[:, :, clean_idx] = z_true[:, :, clean_idx].to(_dtype)
    x_next = latents.to(torch.float64)
    paired_2d_next = paired_2d_init.to(torch.float64) if paired_2d_init is not None else None
    device = x_next.device
    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            paired_2d_cur = paired_2d_next
            if do_inpainting:
                x_cur[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                model_input = torch.cat([x_cur] * 2, dim=0)
                y_cur = torch.cat([y, y_null], dim=0)
                mask_input = torch.cat([masks] * 2, dim=0) if masks is not None else None
                context_input = torch.cat([context, context_null], dim=0) if context is not None else None
            else:
                model_input = x_cur
                y_cur = y
                mask_input = masks
                context_input = context

            cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                paired_2d_cur,
                paired_2d_mods,
                paired_2d_missing_mask,
                cfg_scale,
                t_cur,
                guidance_low,
                guidance_high,
                args.num_classes - 1,
            )

            kwargs = dict(
                y=y_cur,
                masks=mask_input,
                context=context_input,
                cond_imgs=cond_imgs_input,
                cond_mods=cond_mods_input,
                cond_missing_mask=cond_missing_input,
            )
            time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur

            model_out = model(
                model_input.to(dtype=_dtype),
                time_input.to(dtype=_dtype),
                **kwargs,
            )
            d_cur, paired_2d_out = _split_model_outputs(model_out)
            d_cur = d_cur.to(torch.float64)

            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

            paired_2d_vel = _select_cfg_paired_branch(
                paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
            )
            x_next = x_cur + (t_next - t_cur) * d_cur

            if paired_2d_vel is not None and paired_2d_cur is not None:
                paired_2d_vel = paired_2d_vel.to(torch.float64)
                paired_2d_next = paired_2d_cur + (t_next - t_cur) * paired_2d_vel
            else:
                paired_2d_next = None

            paired_2d_next = _apply_paired_2d_inpaint(
                paired_2d_next, z_true_paired_2d, paired_2d_keep_mask
            )

            if heun and (i < num_steps - 1):
                if do_inpainting:
                    x_next[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)
                if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                    model_input = torch.cat([x_next] * 2, dim=0)
                    y_cur = torch.cat([y, y_null], dim=0)
                    mask_input = torch.cat([masks] * 2, dim=0) if masks is not None else None
                    context_input = torch.cat([context, context_null], dim=0) if context is not None else None
                else:
                    model_input = x_next
                    y_cur = y
                    mask_input = masks
                    context_input = context
                cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                    paired_2d_next,
                    paired_2d_mods,
                    paired_2d_missing_mask,
                    cfg_scale,
                    t_next,
                    guidance_low,
                    guidance_high,
                    args.num_classes - 1,
                )

                kwargs = dict(
                    y=y_cur,
                    masks=mask_input,
                    context=context_input,
                    cond_imgs=cond_imgs_input,
                    cond_mods=cond_mods_input,
                    cond_missing_mask=cond_missing_input,
                )
                time_input = torch.ones(model_input.size(0), device=model_input.device, dtype=torch.float64) * t_next

                model_out = model(
                    model_input.to(dtype=_dtype),
                    time_input.to(dtype=_dtype),
                    **kwargs,
                )
                d_prime, paired_2d_prime = _split_model_outputs(model_out)
                d_prime = d_prime.to(torch.float64)

                if cfg_scale > 1.0 and t_next <= guidance_high and t_next >= guidance_low:
                    d_prime_cond, d_prime_uncond = d_prime.chunk(2)
                    d_prime = d_prime_uncond + cfg_scale * (d_prime_cond - d_prime_uncond)

                paired_2d_prime_vel = _select_cfg_paired_branch(
                    paired_2d_prime, cfg_scale, t_next, guidance_low, guidance_high
                )

                x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

                if paired_2d_vel is not None and paired_2d_prime_vel is not None and paired_2d_cur is not None:
                    paired_2d_prime_vel = paired_2d_prime_vel.to(torch.float64)
                    paired_2d_next = paired_2d_cur + (t_next - t_cur) * (0.5 * paired_2d_vel + 0.5 * paired_2d_prime_vel)
                else:
                    paired_2d_next = None

                paired_2d_next = _apply_paired_2d_inpaint(
                    paired_2d_next, z_true_paired_2d, paired_2d_keep_mask
                )

            if do_inpainting:
                x_next[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)

    return x_next, paired_2d_next


def inpainting_euler_maruyama_sampler(
    args,
    model,
    latents,
    y,
    masks=None,
    context=None,
    context_null=None,
    num_steps=20,
    heun=False,
    cfg_scale=1.0,
    guidance_low=0.0,
    guidance_high=1.0,
    path_type="linear",
    z_true=None,
    clean_idx=None,
    paired_2d_init=None,
    paired_2d_mods=None,
    paired_2d_missing_mask=None,
    z_true_paired_2d=None,
    paired_2d_keep_mask=None,
):
    if cfg_scale > 1.0:
        if getattr(args, "cfg_target", "all") == "text":
            # Guide on the prompt alone: the unconditional branch keeps the metadata labels.
            y_null = y
        else:
            y_null = build_meta_y_null(y, args.num_classes)

        if context is not None and context_null is None:
            # The null text the model was trained with is the encoding of "", not zeros;
            # callers should pass context_null.
            context_null = torch.zeros_like(context)

    _dtype = latents.dtype
    t_steps = torch.linspace(1.0, 0.04, num_steps, dtype=torch.float64)
    t_steps = torch.cat([t_steps, torch.tensor([0.0], dtype=torch.float64)])
    do_inpainting = (z_true is not None) and (clean_idx is not None) and (len(clean_idx) > 0)

    if do_inpainting:
        latents[:, :, clean_idx] = z_true[:, :, clean_idx].to(_dtype)
    x_next = latents.to(torch.float64)
    paired_2d_next = paired_2d_init.to(torch.float64) if paired_2d_init is not None else None
    device = x_next.device
    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-2], t_steps[1:-1])):
            dt = t_next - t_cur
            x_cur = x_next
            paired_2d_cur = paired_2d_next
            if do_inpainting:
                x_cur[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                model_input = torch.cat([x_cur] * 2, dim=0)
                y_cur = torch.cat([y, y_null], dim=0)
                mask_input = torch.cat([masks] * 2, dim=0) if masks is not None else None
                context_input = torch.cat([context, context_null], dim=0) if context is not None else None
            else:
                model_input = x_cur
                y_cur = y
                mask_input = masks
                context_input = context

            cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
                paired_2d_cur,
                paired_2d_mods,
                paired_2d_missing_mask,
                cfg_scale,
                t_cur,
                guidance_low,
                guidance_high,
                args.num_classes - 1,
            )

            kwargs = dict(
                y=y_cur,
                masks=mask_input,
                context=context_input,
                cond_imgs=cond_imgs_input,
                cond_mods=cond_mods_input,
                cond_missing_mask=cond_missing_input,
            )
            time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur
            diffusion = compute_diffusion(t_cur)
            eps_i = torch.randn_like(x_cur).to(device)
            deps = eps_i * torch.sqrt(torch.abs(dt))

            model_out = model(
                model_input.to(dtype=_dtype),
                time_input.to(dtype=_dtype),
                **kwargs,
            )
            v_cur, paired_2d_out = _split_model_outputs(model_out)
            v_cur = v_cur.to(torch.float64)

            s_cur = get_score_from_velocity(v_cur, model_input, time_input, path_type=path_type)
            d_cur = v_cur - 0.5 * diffusion * s_cur
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

            x_next = x_cur + d_cur * dt + torch.sqrt(diffusion) * deps

            paired_2d_v = _select_cfg_paired_branch(
                paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
            )

            if paired_2d_v is not None and paired_2d_cur is not None:
                paired_2d_v = paired_2d_v.to(torch.float64)
                paired_2d_time = torch.ones(paired_2d_cur.size(0), device=device, dtype=torch.float64) * t_cur
                paired_2d_score = get_score_from_velocity(
                    paired_2d_v, paired_2d_cur, paired_2d_time, path_type=path_type
                )
                paired_2d_drift = paired_2d_v - 0.5 * diffusion * paired_2d_score
                paired_2d_eps = torch.randn_like(paired_2d_cur).to(device)
                paired_2d_deps = paired_2d_eps * torch.sqrt(torch.abs(dt))
                paired_2d_next = paired_2d_cur + paired_2d_drift * dt + torch.sqrt(diffusion) * paired_2d_deps
            else:
                paired_2d_next = None

            paired_2d_next = _apply_paired_2d_inpaint(
                paired_2d_next, z_true_paired_2d, paired_2d_keep_mask
            )
            if do_inpainting:
                x_next[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)

    t_cur, t_next = t_steps[-2], t_steps[-1]
    dt = t_next - t_cur
    x_cur = x_next

    if do_inpainting:
        x_cur[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)
    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        model_input = torch.cat([x_cur] * 2, dim=0)
        y_cur = torch.cat([y, y_null], dim=0)
        mask_input = torch.cat([masks] * 2, dim=0) if masks is not None else None
        context_input = torch.cat([context, context_null], dim=0) if context is not None else None
    else:
        model_input = x_cur
        y_cur = y
        mask_input = masks
        context_input = context
    paired_2d_cur = paired_2d_next

    cond_imgs_input, cond_mods_input, cond_missing_input = _prepare_joint_state_kwargs(
        paired_2d_cur,
        paired_2d_mods,
        paired_2d_missing_mask,
        cfg_scale,
        t_cur,
        guidance_low,
        guidance_high,
        args.num_classes - 1,
    )

    kwargs = dict(
        y=y_cur,
        masks=mask_input,
        context=context_input,
        cond_imgs=cond_imgs_input,
        cond_mods=cond_mods_input,
        cond_missing_mask=cond_missing_input,
    )
    time_input = torch.ones(model_input.size(0), device=device, dtype=torch.float64) * t_cur

    model_out = model(
        model_input.to(dtype=_dtype),
        time_input.to(dtype=_dtype),
        **kwargs,
    )
    v_cur, paired_2d_out = _split_model_outputs(model_out)
    v_cur = v_cur.to(torch.float64)

    s_cur = get_score_from_velocity(v_cur, model_input, time_input, path_type=path_type)
    diffusion = compute_diffusion(t_cur)
    d_cur = v_cur - 0.5 * diffusion * s_cur
    if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
        d_cur_cond, d_cur_uncond = d_cur.chunk(2)
        d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

    mean_x = x_cur + dt * d_cur

    paired_2d_v = _select_cfg_paired_branch(
        paired_2d_out, cfg_scale, t_cur, guidance_low, guidance_high
    )

    last_pred_main = d_cur.detach().to(torch.float32)
    last_pred_paired_2d = (
        paired_2d_v.detach().to(torch.float32)
        if paired_2d_v is not None else None
    )

    if paired_2d_v is not None and paired_2d_cur is not None:
        paired_2d_v = paired_2d_v.to(torch.float64)
        paired_2d_time = torch.ones(paired_2d_cur.size(0), device=device, dtype=torch.float64) * t_cur
        paired_2d_score = get_score_from_velocity(
            paired_2d_v, paired_2d_cur, paired_2d_time, path_type=path_type
        )
        paired_2d_drift = paired_2d_v - 0.5 * diffusion * paired_2d_score
        paired_2d_eps = torch.randn_like(paired_2d_cur).to(device)
        paired_2d_deps = paired_2d_eps * torch.sqrt(torch.abs(dt))
        paired_2d_next = paired_2d_cur + paired_2d_drift * dt + torch.sqrt(diffusion) * paired_2d_deps
    else:
        paired_2d_next = None


    paired_2d_next = _apply_paired_2d_inpaint(
        paired_2d_next, z_true_paired_2d, paired_2d_keep_mask
    )
    if do_inpainting:
        mean_x[:, :, clean_idx] = z_true[:, :, clean_idx].to(torch.float64)

    return mean_x, paired_2d_next
