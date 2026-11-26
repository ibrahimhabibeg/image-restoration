import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core.degradations import (
    BlurModel,
    DefocusBlur,
    GaussianBlur,
    GaussianNoise,
    JpegCompression,
    LowLightGamma,
    MotionBlur,
    NoBlur,
    NoNoise,
    NoiseModel,
    PoissonNoise,
    SaltAndPepperNoise,
    degrade_blind,
    degrade_known,
)
from core.images import array_to_pil, list_sample_images, load_image
from core.metrics import MetricResult, evaluate_restoration
from core.restorers import diffusion, inverse, wiener

K_OPTIONS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def blur_controls(key_prefix: str) -> BlurModel:
    blur_type = st.selectbox(
        "Blur type",
        ["None", "Gaussian", "Motion", "Defocus"],
        key=f"{key_prefix}_blur_type",
    )
    if blur_type == "Gaussian":
        sigma = st.slider("Sigma", 0.5, 5.0, 1.5, 0.1, key=f"{key_prefix}_sigma")
        kernel_size = st.slider("Kernel size", 3, 31, 15, 2, key=f"{key_prefix}_ksize")
        return GaussianBlur(sigma=sigma, kernel_size=kernel_size)
    if blur_type == "Motion":
        length = st.slider("Length", 3, 35, 15, 2, key=f"{key_prefix}_length")
        angle = st.slider(
            "Angle (deg)", 0.0, 180.0, 0.0, 5.0, key=f"{key_prefix}_angle"
        )
        return MotionBlur(length=length, angle=angle)
    if blur_type == "Defocus":
        radius = st.slider("Radius", 1, 15, 5, 1, key=f"{key_prefix}_radius")
        return DefocusBlur(radius=radius)
    return NoBlur()


def noise_controls(key_prefix: str) -> NoiseModel:
    noise_type = st.selectbox(
        "Noise type",
        ["None", "Gaussian", "Poisson"],
        key=f"{key_prefix}_noise_type",
    )
    if noise_type == "Gaussian":
        sigma = st.slider(
            "Noise sigma",
            0.005,
            0.20,
            0.05,
            0.005,
            format="%.3f",
            key=f"{key_prefix}_noise_sigma",
        )
        return GaussianNoise(sigma=sigma)
    if noise_type == "Poisson":
        peak = st.slider(
            "Photon peak", 5.0, 200.0, 50.0, 5.0, key=f"{key_prefix}_poisson_peak"
        )
        return PoissonNoise(peak=peak)
    return NoNoise()


def run_timed(fn, *args) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    output = fn(*args)
    return output, time.perf_counter() - start


def render_header() -> None:
    st.title("Image Restoration")
    st.caption(
        "Practical Exam for the Image Processing course (CSC408) at Suez Canal University."
    )
    st.info(
        "Special thanks to the course instructor, **Prof. Ghada El Taweel**, for her guidance and support throughout the course."
    )


def render_results(results: dict) -> None:
    st.subheader("Restoration Results")
    deg_m: MetricResult = results["degraded_metrics"]
    methods = results["methods"]

    cols = st.columns(3)
    for col, (name, image, metrics) in zip(cols, methods):
        with col:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.image(array_to_pil(image), width="stretch")
                psnr_delta = (
                    f"{metrics.psnr - deg_m.psnr:+.2f}"
                    if math.isfinite(metrics.psnr) and math.isfinite(deg_m.psnr)
                    else None
                )
                row1 = st.columns(2)
                row1[0].metric(
                    "PSNR (dB) ⬆️",
                    f"{metrics.psnr:.2f}",
                    delta=psnr_delta,
                    delta_color="normal",
                    help="Higher is better",
                )
                row1[1].metric(
                    "SSIM ⬆️",
                    f"{metrics.ssim:.4f}",
                    delta=f"{metrics.ssim - deg_m.ssim:+.4f}",
                    delta_color="normal",
                    help="Higher is better",
                )
                row2 = st.columns(2)
                row2[0].metric(
                    "LPIPS ⬇️",
                    f"{metrics.lpips:.4f}",
                    delta=f"{metrics.lpips - deg_m.lpips:+.4f}",
                    delta_color="inverse",
                    help="Lower is better",
                )
                row2[1].metric(
                    "Time (s) ⬇️",
                    f"{metrics.runtime_sec:.3f}",
                    help="Lower is better",
                )

    st.subheader("Quantitative Comparison")
    rows = [
        {
            "Method": "Degraded",
            "PSNR (dB) ⬆️": deg_m.psnr,
            "SSIM ⬆️": deg_m.ssim,
            "LPIPS ⬇️": deg_m.lpips,
            "Time (s) ⬇️": np.nan,
        }
    ]
    for name, _, m in methods:
        rows.append(
            {
                "Method": name,
                "PSNR (dB) ⬆️": m.psnr,
                "SSIM ⬆️": m.ssim,
                "LPIPS ⬇️": m.lpips,
                "Time (s) ⬇️": m.runtime_sec,
            }
        )

    df = pd.DataFrame(rows)
    restorer_idx = df.index[1:]
    highlight = "rgba(46, 160, 67, 0.25)"
    styled = df.style.highlight_max(
        subset=(restorer_idx, ["PSNR (dB) ⬆️", "SSIM ⬆️"]), color=highlight
    ).highlight_min(subset=(restorer_idx, ["LPIPS ⬇️", "Time (s) ⬇️"]), color=highlight)

    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        column_config={
            "PSNR (dB) ⬆️": st.column_config.NumberColumn(
                "PSNR (dB) ⬆️",
                help="Peak Signal-to-Noise Ratio — higher is better (pixel accuracy)",
                format="%.2f",
            ),
            "SSIM ⬆️": st.column_config.NumberColumn(
                "SSIM ⬆️",
                help="Structural Similarity Index — higher is better (0 to 1)",
                format="%.4f",
            ),
            "LPIPS ⬇️": st.column_config.NumberColumn(
                "LPIPS ⬇️",
                help="Learned Perceptual Image Patch Similarity — lower is better",
                format="%.4f",
            ),
            "Time (s) ⬇️": st.column_config.NumberColumn(
                "Time (s) ⬇️",
                help="Execution time in seconds — lower is better",
                format="%.3f",
            ),
        },
    )


def sample_picker(samples: list[Path]) -> Path:
    if (
        "selected_sample" not in st.session_state
        or st.session_state["selected_sample"] not in samples
    ):
        st.session_state["selected_sample"] = samples[0]

    selected: Path = st.session_state["selected_sample"]
    with st.popover(f"Test image: {selected.stem}", width="stretch"):
        cols = st.columns(2)
        for idx, path in enumerate(samples):
            with cols[idx % 2]:
                st.image(str(path), width="stretch")
                is_selected = path == selected
                if st.button(
                    path.stem,
                    key=f"pick_{path.stem}",
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                ):
                    st.session_state["selected_sample"] = path
                    st.rerun()
    return selected


def main() -> None:
    st.set_page_config(page_title="Image Restoration", layout="wide")

    samples = list_sample_images()
    if not samples:
        st.error("No sample images found in assets/samples/.")
        st.stop()

    with st.sidebar:
        regime = st.radio("Regime", ["Known Degradation", "Blind Degradation"])
        selected_path = sample_picker(samples)
        seed = int(st.number_input("Random seed", min_value=0, value=42, step=1))

        clean_img = load_image(selected_path)

        st.divider()
        st.subheader("Degradation")
        if regime == "Known Degradation":
            blur = blur_controls("known_deg")
            noise = noise_controls("known_deg")
            degraded_img = degrade_known(clean_img, blur, noise, seed=seed)
        else:
            steps = []
            deg_blur = blur_controls("blind_deg")
            if not isinstance(deg_blur, NoBlur):
                steps.append(deg_blur)
            if st.checkbox("Low-Light / Gamma", value=False, key="blind_gamma_on"):
                gamma = st.slider("Gamma", 1.0, 4.0, 2.2, 0.1, key="blind_gamma")
                steps.append(LowLightGamma(gamma=gamma))
            deg_noise = noise_controls("blind_deg")
            if not isinstance(deg_noise, NoNoise):
                steps.append(deg_noise)
            if st.checkbox("Salt & Pepper Noise", value=False, key="blind_sp_on"):
                prob = st.slider(
                    "Corruption prob", 0.01, 0.25, 0.05, 0.01, key="blind_sp_prob"
                )
                steps.append(SaltAndPepperNoise(prob=prob))
            if st.checkbox("JPEG Compression", value=True, key="blind_jpeg_on"):
                quality = st.slider("JPEG quality", 5, 95, 20, 5, key="blind_jpeg_q")
                steps.append(JpegCompression(quality=quality))
            degraded_img = degrade_blind(clean_img, steps, seed=seed)

        st.divider()
        st.subheader("Restorer Settings")
        if regime == "Known Degradation":
            st.caption(
                "Inverse and Wiener filters use the known degradation automatically."
            )
            with st.expander("Diffusion (DPS)", expanded=True):
                guidance_scale = st.slider(
                    "Guidance scale", 0.1, 2.0, 0.8, 0.05, key="dps_scale"
                )
                dps_steps = st.slider(
                    "Sampling steps", 50, 500, 100, 25, key="dps_steps"
                )
        else:
            with st.expander("Inverse Filter", expanded=False):
                inv_blur = blur_controls("blind_inv")
            with st.expander("Wiener Filter", expanded=False):
                wiener_blur = blur_controls("blind_wiener")
                auto_k = st.checkbox(
                    "Auto-estimate K", value=True, key="blind_wiener_auto_k"
                )
                k_val = (
                    0.01
                    if auto_k
                    else st.select_slider(
                        "K (NSR)",
                        options=K_OPTIONS,
                        value=1e-2,
                        format_func=lambda v: f"{v:g}",
                        key="blind_wiener_k",
                    )
                )
            with st.expander("Diffusion (SDEdit)", expanded=True):
                strength = st.slider(
                    "Strength", 0.05, 1.0, 0.4, 0.05, key="sdedit_strength"
                )
                sdedit_steps = st.slider(
                    "Sampling steps", 10, 200, 50, 10, key="sdedit_steps"
                )

        run_clicked = st.button("Run Restoration", type="primary", width="stretch")

    render_header()
    st.subheader(f"Mode: {regime}")

    orig_col, deg_col, _ = st.columns([1, 1, 2])
    with orig_col:
        st.markdown("**Original**")
        st.image(array_to_pil(clean_img), width=256)
    with deg_col:
        st.markdown("**Degraded**")
        st.image(array_to_pil(degraded_img), width=256)

    if run_clicked:
        with st.spinner("Running restoration methods..."):
            if regime == "Known Degradation":
                inv_out, inv_t = run_timed(
                    inverse.restore, degraded_img, blur, noise, inverse.InverseParams()
                )
                wie_out, wie_t = run_timed(
                    wiener.restore, degraded_img, blur, noise, wiener.WienerParams()
                )
                diff_out, diff_t = run_timed(
                    diffusion.restore,
                    degraded_img,
                    blur,
                    noise,
                    diffusion.DiffusionParams(
                        guidance_scale=guidance_scale, num_steps=dps_steps, seed=seed
                    ),
                )
            else:
                inv_out, inv_t = run_timed(
                    inverse.restore_blind,
                    degraded_img,
                    inverse.BlindInverseParams(assumed_blur=inv_blur),
                )
                wie_out, wie_t = run_timed(
                    wiener.restore_blind,
                    degraded_img,
                    wiener.BlindWienerParams(
                        assumed_blur=wiener_blur, auto_k=auto_k, k=k_val
                    ),
                )
                diff_out, diff_t = run_timed(
                    diffusion.restore_blind,
                    degraded_img,
                    diffusion.BlindDiffusionParams(
                        strength=strength, num_steps=sdedit_steps, seed=seed
                    ),
                )

            st.session_state["results"] = {
                "regime": regime,
                "degraded_metrics": evaluate_restoration(clean_img, degraded_img),
                "methods": [
                    (
                        "Inverse Filter",
                        inv_out,
                        evaluate_restoration(clean_img, inv_out, inv_t),
                    ),
                    (
                        "Wiener Filter",
                        wie_out,
                        evaluate_restoration(clean_img, wie_out, wie_t),
                    ),
                    (
                        "Diffusion",
                        diff_out,
                        evaluate_restoration(clean_img, diff_out, diff_t),
                    ),
                ],
            }

    results = st.session_state.get("results")
    if results and results["regime"] == regime:
        render_results(results)
    else:
        st.info(
            "Configure degradation and restorer settings in the sidebar, then click Run Restoration."
        )


if __name__ == "__main__":
    main()
