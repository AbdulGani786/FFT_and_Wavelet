FFT & Wavelet Analysis of Solar Doppler and Magnetic Field Data

### Overview
This repository provides a Python implementation for performing **Fourier Transform (FFT)** and **Continuous Wavelet Transform (CWT)** analyses on solar photospheric velocity and magnetic field time-series data.  
It allows investigation of **oscillatory behaviour before and after a solar flare event** using time–frequency methods.

The analysis compares:
- Doppler velocity variations (from `doppler x_20110309.txt`), and  
- Magnetic field fluctuations (from `hmi x_20110309.txt`),  

and identifies dominant periodicities and correlations in both **pre-flare** and **post-flare** intervals.

---

### Features
- **Reads ASCII data tables** of magnetic field and Doppler velocity.  
- **Interpolates** and **smooths** data using spline and Savitzky–Golay filters.  
- **Fits polynomial trends** to remove long-term drifts (detrending).  
- **Computes FFT power spectra** to identify dominant frequencies.  
- **Performs wavelet analysis (Morlet basis)** to study time-localized oscillations.  
- **Visualizes results**:  
  - Time series before/after detrending  
  - FFT power spectra with peak detection  
  - Wavelet power spectrum and global wavelet spectrum  

---

### Methods Summary

#### 1. **Preprocessing**
- Interpolation (`InterpolatedUnivariateSpline`) for uniform time sampling.  
- Smoothing with `savgol_filter` to suppress noise.  
- Polynomial regression (`sklearn.linear_model.LinearRegression`) to extract background trends.  
- Mean subtraction for normalization.

#### 2. **Spectral Analysis**
- FFT (`scipy.fft.rfft`) to extract dominant frequencies in the signal.  
- Peak identification using `find_peaks`.

#### 3. **Wavelet Analysis**
- Uses **Morlet wavelet** via custom functions `wavelet()` and `wave_signif()` (from `waveletFunctions.py`).  
- Calculates wavelet power spectrum, cone of influence (COI), and significance levels.  
- Produces **global wavelet spectra** to identify dominant time periods.  

---

###  Dependencies
Install the required packages:

```bash
pip install -r FFT_Wavelet_Analysis_requirements.txt
```

**Requirements:**
```
numpy
scipy
matplotlib
astropy
scikit-learn
pywavelets
shap
waveletFunctions (custom module in repo)
```

>  Ensure that the file `waveletFunctions.py` (included in the repository or adapted from Torrence & Compo 1998) is available in your working directory or Python path.

---

###  Data Input
Place the following ASCII files in the working directory:
```
hmi x_20110309.txt
doppler x_20110309.txt
```

These should contain:
- **Column 1–2:** Date and time  
- **Column 3–8:** Pixel or region-wise physical quantities (e.g., velocity or magnetic field)  

---

### How to Run
Run the cleaned Python script directly:

```bash
python FFT_Wavelet_Analysis_clean.py
```

or open the notebook version for interactive use:
```bash
jupyter notebook FFT_Wavelet_Analysis_clean.ipynb
```

---

###  Output
The script generates multiple figures:

1. **Time-series plots** (velocity and magnetic field, pre- and post-flare)
2. **FFT Power Spectrum**
3. **Wavelet Power Spectrum** with significance contours
4. **Global Wavelet Spectrum**

Dominant oscillation periods (in minutes) are printed in the terminal.

---

### References
- Torrence, C. & Compo, G. P. (1998). *A Practical Guide to Wavelet Analysis.* Bulletin of the American Meteorological Society, **79**, 61–78.  
- Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). *Application of the cross wavelet transform and wavelet coherence to geophysical time series.* Nonlinear Processes in Geophysics, **11**, 561–566.

---

### 🧑‍💻 Author
Prepared and structured by **Abdul Gani**,  
