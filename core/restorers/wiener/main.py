from dataclasses import dataclass, field # dy library btsahl 2ny 2a3ml clases so8ayara
                                           # t4il 4wayt parameters momkn 2a7tagha
import numpy as np
from scipy.ndimage import convolve  # dy by3ady filter so8ayar 3ala 2lsora

from core.degradations import (  # 2anwa3 2l blur w 2lnoise 2ly 3andy
    BlurModel,
    GaussianNoise,
    NoBlur,
    NoiseModel,
    PoissonNoise,
)


MIN_K = 1e-6 # basabt rakm ll k 3l4an 3omro ma yb2a zero 3l4an ma3ml4 divided 0
BLIND_MIN_K = 1e-2 # nafs 2lfkra bas lma makon4 3arf 2l blur 2l7a2i2y bas dah rakm 2a3la 4waya 
                # 3l4an lma 2lsora btd8t 


@dataclass
class WienerParams: # ya3ny masalan dy 2awl class so8ayara kol hadafha 2nha t4il kimt 2l k 
                    # lw 2na 7atat rakm hasta5dmo w haykon float w lw m7att4.
                    # hayb2a none 2w 2ly hwa fady w sa3tha 2l code hwa 2ly hay7sbo lwa7do
                    # dah fy 7alt 2n 2l blur ma3rof
    k: float | None = None


@dataclass
class BlindWienerParams:  # hna ba2a 2na fy 7alt 2l blind 2ny m4 3arf 2lblur 2ad 2ah 
    assumed_blur: BlurModel = field(default_factory=NoBlur) # dah 2l bluur 2ly bn5amno fa fltabi3y baftrd 2n mafi4 blur 
    auto_k: bool = True # hna ba2ol 2ny 2a7sb 2l k lwa7dy lw dy b true 
    k: float = 0.01 # tab lw hya b false ba5od 2lrakm dah hwa 2l k 


def _psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray: # dy function kol 2ly bt3mlo 2nha bt7awl 2l blur ll h 
 
    psf = np.asarray(psf, dtype=np.float32) # hna 2na bat2akd 2n 2l blur 3bara 3an matrix kolaha 2arkam 
    if psf.ndim != 2 or not np.isfinite(psf).all(): # lazm 2l2arkam dy maykon4 fiha wla null w tkon 2d 
        raise ValueError("PSF must be a finite 2D array.") # 8ar kdah 2l program hayo2af

    height, width = shape # 3l4an n3rf n7awl 2l blur lazm ykon hwa w 2lsora 2ad ba3d fa bagib m2as 2lsora
    kh, kw = psf.shape    # w m2as 2lblur w 2at2akd 2nohom 2ad ba3d
    if kh > height or kw > width:
        raise ValueError("PSF dimensions cannot exceed image dimensions.")

    padded = np.zeros((height, width), dtype=np.float32) # hna ba3ml matrix kolaha zeros w tkon 2ad 2lsora bzabt
    padded[:kh, :kw] = psf                               # w bansa5 2lblur fy fl upper corner 3l4an 2a3rf 2a3ml 2l Fourier transform
    padded = np.roll(padded, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(padded) # ba3ml 3ala 2l blur matrix dy 2l fourier transform 3l4an 2atala3 2l H 


def _known_noise_variance(image: np.ndarray, noise: NoiseModel) -> float: # hna 2na ba4ta8al 3ala 2lnoise 
    if isinstance(noise, GaussianNoise): # lw 2lnoise no3ha gaussian fa ba5liha kwatha sigma power 2
        return float(noise.sigma**2)
    if isinstance(noise, PoissonNoise): # hna 2l noise lw poison fa btb2a kawya 2awy 2w bayna fl 2amakn 2lmnawara fa 
        return float(np.mean(np.clip(image, 0.0, 1.0)) / noise.peak) # kwtha mn 2lmean bta3 image brightness w ba2smo 3ala 2l peak 
    return 0.0                                                       


_IMMERKAER_MASK = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32
)  # dah high pass filter so8ayar 3*3 by3ady 3ala 2lsora w bytala3 kol 2l noise 


def _estimated_noise_variance(image: np.ndarray) -> float:# dy function kol waziftha 2nha 
    height, width = image.shape[:2]                       # ttla3 2lnoise blta2dir kdah fy 7alt 2l blined
    sigmas = []
    for channel in range(image.shape[2]):
        response = convolve(image[:, :, channel], _IMMERKAER_MASK, mode="reflect") # hna kol 2lfkra 2ny bam4y 3lsora kolaha w 2atab2 3alaha 2lfilter dah
        response = response[1:-1, 1:-1]                                            # _IMMERKAER_MASK  w fl2a5r ba3ml 7sba math bagam3 2lnoise w 2a7wlha l sigma
        sigma = np.sqrt(np.pi / 2.0) * np.abs(response).sum() / (6.0 * (height - 2) * (width - 2))
        sigmas.append(sigma)
    return float(np.mean(sigmas) ** 2) # fl2a5r ba5od 2l 3  sigma 2ly 3andy 
                                       # w bagib 2l mean bta3hom 3l4an yb2a m3aya kima wa7da

def _nsr_from_variances(image: np.ndarray, noise_var: float) -> float: # babtdy hna 2a7sb 2l k mn 2l noise 2ly 3andy
    total_var = float(np.var(image)) # hna 2na bagib 2l total variance bta3 2lsora ya3ny 2lfa2 maban 2lnoise w 1lsora 2l3adya
    signal_var = max(total_var - noise_var, 1e-8) # w 2na 3l4an 2a7sb 2l k m7taga variance 2lsora nafsaha w 2lnoise fa 
    return float(np.clip(noise_var / signal_var, MIN_K, 1e3)) # ba4il 2lnose variance mn 2ltotal variance fa ytba2aly 2l variance bt3a3t 2lsora nafsha fa 2agib
                                                              # mnha 2l k 

def _wiener_filter(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    k: float,
) -> np.ndarray:
    image = np.asarray(degraded_img, dtype=np.float32)

    if image.ndim != 3 or image.shape[2] != 3:                          # hna 2na bat2akd mn 3 7agat 
        raise ValueError("Expected an RGB image with shape (H, W, 3).") # 2n 2lsora mlawna (h * w * 3 colours)
    if not np.isfinite(image).all():                                    # kol 2arkamha sa7i7a w mafi4 rakm 8arib
        raise ValueError("Input image contains invalid values.")        # 2l k b positive
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    psf = np.asarray(degradation.get_psf(), dtype=np.float32) # hna 2na bat2akd 2n 2l blur bykon mwaza3 2l brightness
    if not np.isclose(psf.sum(), 1.0):                        # 3ala 2l pixels bltasawy fa ba7awlo l matrix w 2ahma3 2arkamha 
        raise ValueError("PSF must be normalized to sum to 1.") # w 2at2akd 2nha 2orayba mn 2l 1

    H = _psf_to_otf(psf, image.shape[:2]) # bagib 2l h mn 2lfunction 2ly 3amlnaha fo2 
    wiener_gain = np.conj(H) / (np.abs(H) ** 2 + k) # ba7sb 2l winer filter
    wiener_gain[0, 0] = 1.0

    restored = np.empty_like(image, dtype=np.float32) # bagahz matrix fadya 3l4an 2a7ot fiha 2l final imgae 
    for channel in range(3):                          # bgbha b2any b3ady 3ala kol lon w ba3ml fourier transform 
        G = np.fft.fft2(image[:, :, channel])         #2a3mlo multiply 2l winer filter w ba3d kdah inverse fourier transform 
        restored[:, :, channel] = np.fft.ifft2(wiener_gain * G).real # ba5od ba3d kdah 2lgoz2 2lreal mn 2l image

    return np.clip(restored, 0.0, 1.0).astype(np.float32)


def restore( #dy 2l7ta 2ly bad5ol fiha llknown mode 
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: WienerParams | None = None,
) -> np.ndarray:
    params = params if params is not None else WienerParams() # ba2ol lw m5atr4 2ay 7aga ba5od 2l defaults 

    if params.k is not None: # lw da5l k basta5dmha 
        k = params.k
    else:
        noise_var = _known_noise_variance(degraded_img, noise)
        k = _nsr_from_variances(degraded_img, noise_var)

    return _wiener_filter(degraded_img, degradation, k)


def restore_blind( # bad5ol 2l blind mode 
    degraded_img: np.ndarray,
    params: BlindWienerParams | None = None,
) -> np.ndarray:
    params = params if params is not None else BlindWienerParams()

    if params.auto_k:
        noise_var = _estimated_noise_variance(degraded_img)
        k = _nsr_from_variances(degraded_img, noise_var)
        if params.assumed_blur.get_psf().shape != (1, 1):
            k = max(k, BLIND_MIN_K)
    else:
        k = params.k #g, 2; auto k ma2fola basta5dm 2ly 2luser 7attha

    return _wiener_filter(degraded_img, params.assumed_blur, k)
