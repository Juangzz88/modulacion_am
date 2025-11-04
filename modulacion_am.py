#!/usr/bin/env python3
"""
am_simulation.py

Simulación y análisis de modulación en amplitud (AM).
Genera gráficas (tiempo y frecuencia), añade ruido, atenuación y distorsión,
demodula (coherente y detector de envolvente) y guarda resultados en outputs/.
"""

import os
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.io import wavfile

# ----------------------------
# Parámetros (editable)
# ----------------------------
fs = 200_000            # frecuencia de muestreo (Hz)
T = 0.02                # duración de la señal (s)
f1 = 400.0              # componente 1 (Hz)
f2 = 1200.0             # componente 2 (Hz)
fc = 30_000.0           # frecuencia de la portadora (Hz)
Ac = 1.0                # amplitud portadora
mu = 0.8                # índice de modulación (0..1)
snr_values = [30, 10, 0]   # SNRs en dB a probar
atten_factors = [0.7, 0.3] # factores de atenuación
clip_levels = [0.9, 0.5]   # niveles para distorsión (soft clip)
save_wav = True            # si True guarda WAVs en outputs/

# ----------------------------
# Preparación
# ----------------------------
out_dir = "outputs"
os.makedirs(out_dir, exist_ok=True)
t = np.arange(0, T, 1/fs)

# ----------------------------
# Señal de mensaje
# ----------------------------
m = 0.6*np.sin(2*np.pi*f1*t) + 0.3*np.sin(2*np.pi*f2*t)
m = m / np.max(np.abs(m))  # normalizar

# ----------------------------
# Funciones auxiliares
# ----------------------------
def am_modulate(message, carrier_freq, t, mu=0.8, Ac=1.0):
    carrier = np.cos(2*np.pi*carrier_freq*t)
    s = Ac * (1 + mu * message) * carrier
    return s, carrier

def compute_spectrum(x, fs):
    N = len(x)
    X = rfft(x * np.hanning(N))
    freqs = rfftfreq(N, 1/fs)
    mag = np.abs(X) / (N/2)
    return freqs, mag

def add_awgn(signal_in, snr_db):
    sig_pow = np.mean(signal_in**2)
    snr_linear = 10**(snr_db/10.0)
    noise_pow = sig_pow / snr_linear
    noise = np.sqrt(noise_pow) * np.random.randn(len(signal_in))
    return signal_in + noise

def soft_clip(x, clip_level):
    return clip_level * np.tanh(x / clip_level)

# ----------------------------
# Modulación
# ----------------------------
s_am, carrier = am_modulate(m, fc, t, mu=mu, Ac=Ac)

# ----------------------------
# Guardar WAVs (opcional)
# ----------------------------
def save_wav_file(filename, data, fs, scale_to_int16=True):
    if scale_to_int16:
        # Escalar a int16
        maxv = np.max(np.abs(data))
        if maxv > 0:
            scaled = (data / maxv * 0.9 * 32767).astype(np.int16)
        else:
            scaled = (data * 32767).astype(np.int16)
        wavfile.write(filename, fs, scaled)
    else:
        # Guardar float32 (no recomendado para compatibilidad general)
        wavfile.write(filename, fs, data.astype(np.float32))

if save_wav:
    try:
        save_wav_file(os.path.join(out_dir, "mensaje.wav"), m, int(fs))
        save_wav_file(os.path.join(out_dir, "am_raw.wav"), s_am, int(fs))
    except Exception as e:
        print("Advertencia: no se pudo guardar WAVs:", e)

# ----------------------------
# Graficar señal y espectro
# ----------------------------
def plot_time(x, t, title, filename, samples=2000):
    plt.figure(figsize=(9,3))
    plt.plot(t[:samples], x[:samples])
    plt.title(title)
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_spectrum(x, fs, title, filename, xlim=None):
    freqs, mag = compute_spectrum(x, fs)
    plt.figure(figsize=(9,3))
    plt.plot(freqs, mag)
    if xlim:
        plt.xlim(xlim)
    plt.title(title)
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Magnitud")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

plot_time(m, t, "Señal de mensaje (tiempo) - segmento", os.path.join(out_dir, "mensaje_tiempo.png"))
plot_spectrum(m, fs, "Espectro de la señal de mensaje", os.path.join(out_dir, "mensaje_espectro.png"), xlim=(0,5000))
plot_time(s_am, t, "Señal AM (tiempo) - segmento", os.path.join(out_dir, "am_tiempo.png"))
plot_spectrum(s_am, fs, "Espectro de la señal AM", os.path.join(out_dir, "am_espectro.png"), xlim=(0,60000))

# ----------------------------
# Aplicar ruido y analizar
# ----------------------------
noisy_signals = {}
for snr in snr_values:
    noisy = add_awgn(s_am, snr)
    noisy_signals[snr] = noisy
    plot_time(noisy, t, f"Señal AM con ruido AWGN (SNR={snr} dB)", os.path.join(out_dir, f"am_ruido_{snr}dB_tiempo.png"))
    plot_spectrum(noisy, fs, f"Espectro Señal AM con ruido (SNR={snr} dB)", os.path.join(out_dir, f"am_ruido_{snr}dB_espectro.png"), xlim=(0,60000))

# ----------------------------
# Atenuación y distorsión
# ----------------------------
for a in atten_factors:
    s_att = a * s_am
    plot_time(s_att, t, f"Señal AM atenuada (factor {a})", os.path.join(out_dir, f"am_atenuada_{int(a*100)}pct_tiempo.png"))

for cl in clip_levels:
    s_dist = soft_clip(s_am, cl)
    plot_time(s_dist, t, f"Señal AM con distorsión suave (clip_level={cl})", os.path.join(out_dir, f"am_distorsion_cl{int(cl*100)}_tiempo.png"))

# ----------------------------
# Demodulación
# ----------------------------
def coherent_demodulate(x, carrier_freq, t, fs, cutoff=3000):
    prod = x * np.cos(2*np.pi*carrier_freq*t)
    b, a = signal.butter(5, cutoff/(fs/2), btype='low')
    recovered = signal.filtfilt(b, a, prod)
    recovered = recovered - np.mean(recovered)
    if np.max(np.abs(recovered)) != 0:
        recovered = recovered / np.max(np.abs(recovered))
    return recovered

def envelope_demodulate(x, fs, cutoff=3000):
    env = np.abs(signal.hilbert(x))
    b, a = signal.butter(5, cutoff/(fs/2), btype='low')
    recovered = signal.filtfilt(b, a, env)
    recovered = recovered - np.mean(recovered)
    if np.max(np.abs(recovered)) != 0:
        recovered = recovered / np.max(np.abs(recovered))
    return recovered

scenarios = {
    "limpia": s_am,
    "ruido_10dB": noisy_signals.get(10, add_awgn(s_am, 10)),
    "ruido_0dB": noisy_signals.get(0, add_awgn(s_am, 0)),
    "atenuada_30pct": 0.3 * s_am,
    "dist_cl50": soft_clip(s_am, 0.5)
}

results = {}
for name, sig in scenarios.items():
    rec_coh = coherent_demodulate(sig, fc, t, fs)
    rec_env = envelope_demodulate(sig, fs)
    results[name] = {"coh": rec_coh, "env": rec_env}
    # Graficar comparaciones
    plot_time(m, t, f"Mensaje original - referencia ({name})", os.path.join(out_dir, f"mensaje_ref_{name}.png"))
    plot_time(rec_coh, t, f"Demodulación coherente ({name})", os.path.join(out_dir, f"demod_coh_{name}.png"))
    plot_time(rec_env, t, f"Detector de envolvente ({name})", os.path.join(out_dir, f"demod_env_{name}.png"))

    # Comparación sobre segmento corto
    plt.figure(figsize=(9,3))
    plt.plot(t[:2000], m[:2000], label="mensaje (original)")
    plt.plot(t[:2000], rec_coh[:2000], label="demod. coherente", linestyle='--')
    plt.title(f"Comparación: mensaje vs demodulación coherente ({name})")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (normalizado)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"comparacion_coh_{name}.png"))
    plt.close()

    plt.figure(figsize=(9,3))
    plt.plot(t[:2000], m[:2000], label="mensaje (original)")
    plt.plot(t[:2000], rec_env[:2000], label="detector envolvente", linestyle='--')
    plt.title(f"Comparación: mensaje vs detector de envolvente ({name})")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (normalizado)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"comparacion_env_{name}.png"))
    plt.close()

# ----------------------------
# Calcular errores (MSE)
# ----------------------------
print("Errores (MSE) normalizados por escenario:")
for name in results:
    # recortar para evitar efectos de borde
    rec_c = results[name]["coh"][1000:-1000]
    rec_e = results[name]["env"][1000:-1000]
    orig = m[1000:-1000]
    mse_coh = mean_squared_error(orig, rec_c)
    mse_env = mean_squared_error(orig, rec_e)
    print(f" - {name}: MSE coherente = {mse_coh:.6f}, MSE envolvente = {mse_env:.6f}")

print("\nImágenes y archivos guardados en:", out_dir)
for f in sorted(os.listdir(out_dir)):
    print(" -", f)
