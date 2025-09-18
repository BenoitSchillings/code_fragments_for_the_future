import numpy as np
from scipy import signal
from scipy.optimize import curve_fit

def estimate_background(image, sigma_clip=3.0, max_iters=5):
    """
    Estimates the background median and stddev using sigma-clipping.
    """
    data = image.copy().ravel()
    for _ in range(max_iters):
        median, std = np.nanmedian(data), np.nanstd(data)
        if std == 0: break
        mask = np.abs(data - median) < sigma_clip * std
        if np.sum(~mask) == 0: break
        data[~mask] = np.nan
    return np.nanmedian(data), np.nanstd(data)

def centroid_ultimate(image, fwhm_guess=5.0):
    """
    The ultimate centroiding algorithm using a matched filter for the initial guess.
    1. Estimates and subtracts background.
    2. Uses a matched filter (convolution) to find a robust initial guess.
    3. Performs a bounded, circular Gaussian fit on the original data.
    """
    # Step 1: Background subtraction
    bg_median, bg_std = estimate_background(image)
    subtracted_image = image - (bg_median if not np.isnan(bg_median) else 0)

    # Step 2: Matched filter for initial guess
    sigma_for_kernel = fwhm_guess / 2.35482
    kernel = np.outer(signal.windows.gaussian(int(sigma_for_kernel*8+1), sigma_for_kernel),
                      signal.windows.gaussian(int(sigma_for_kernel*8+1), sigma_for_kernel))
    smoothed_image = signal.convolve2d(subtracted_image, kernel, mode="same")
    
    try:
        y_guess, x_guess = np.unravel_index(np.argmax(smoothed_image), smoothed_image.shape)
    except ValueError:
        return None, None

    # Step 3: Fit with the robust circular model
    sigma_guess = fwhm_guess / 2.35482
    return centroid_hybrid(subtracted_image, x_guess, y_guess, sigma_guess, use_robust_fit=True, bg_std=bg_std)

def centroid_hybrid(image, x_guess, y_guess, sigma_guess, use_robust_fit=False, bg_std=0, window_size=15):
    """
    Helper function for fitting.
    """
    half_win = window_size // 2
    x_min, x_max = max(0, int(x_guess - half_win)), min(image.shape[1], int(x_guess + half_win + 1))
    y_min, y_max = max(0, int(y_guess - half_win)), min(image.shape[0], int(y_guess + half_win + 1))
    window = image[y_min:y_max, x_min:x_max]
    if window.shape[0] < 4 or window.shape[1] < 4: return x_guess, y_guess

    y_win_grid, x_win_grid = np.mgrid[0:window.shape[0], 0:window.shape[1]]
    x_guess_in_window, y_guess_in_window = x_guess - x_min, y_guess - y_min

    try:
        initial_guess = (window.max(), x_guess_in_window, y_guess_in_window, sigma_guess, 0)
        bounds = ([0, 0, 0, 0, -bg_std], [window.max()*1.5, window.shape[1], window.shape[0], window.shape[1], bg_std])
        popt, _ = curve_fit(gaussian_2d_circular, (x_win_grid, y_win_grid), window.ravel(), p0=initial_guess, bounds=bounds)
        return popt[1] + x_min, popt[2] + y_min
    except (RuntimeError, ValueError):
        return x_guess, y_guess

def gaussian_2d_circular(xy, amplitude, x0, y0, sigma, offset):
    """A circular 2D Gaussian function."""
    x, y = xy
    return offset + amplitude * np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * sigma**2))
