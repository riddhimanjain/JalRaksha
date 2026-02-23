"""
JalRaksha - Acoustic Pipe Inspection Tool
==========================================

Sends a pressure pulse down a water pipe and analyzes the returning echoes
to detect anomalies (leaks, cracks, illegal connections).

Analysis methods:
  1. FFT - frequency breakdown of the echo signal
  2. Cepstrum - FFT of FFT; converts frequency ripples into distances
  3. CWT - time-frequency heatmap via Morlet wavelet
  4. Spectral Change - diff between baseline and current recording
  5. Cross-Correlation - two-sensor triangulation for leak location
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ==============================================================================
# 1. SETTINGS & PHYSICAL CONSTANTS
# ==============================================================================

waveSpeed = 1200.0        # m/s, speed of sound in water pipe
sampleRate = 2000         # Hz
signalDuration = 1.5      # seconds of recording

numSamples = int(sampleRate * signalDuration)
timeStep = 1.0 / sampleRate
timeAxis = np.arange(numSamples) * timeStep

outputFolder = "./"

# ==============================================================================
# 2. SIGNAL SIMULATION
# ==============================================================================

def gaussianPulse(t, tCenter, width):
    """Simple bell-shaped pressure pulse."""
    return np.exp(-(t - tCenter) ** 2 / (2 * width ** 2))


def buildSignal(reflectors, pulseCenterTime=0.02, pulseWidth=0.003, noiseLevel=0.02, randomSeed=42):
    """
    Simulates a sensor recording: initial pulse + delayed echoes + noise.
    reflectors: list of (distance_m, reflection_strength) tuples.
    """
    rng = np.random.default_rng(randomSeed)

    # Start with the outgoing pulse
    signal = gaussianPulse(timeAxis, pulseCenterTime, pulseWidth)

    # Layer in echoes from each reflector
    for distance, reflectionStrength in reflectors:
        roundTripTime = 2.0 * distance / waveSpeed
        signal += reflectionStrength * gaussianPulse(timeAxis, pulseCenterTime + roundTripTime, pulseWidth)

    # Add sensor noise
    signal += rng.normal(0, noiseLevel, numSamples)

    return signal

# ==============================================================================
# 3. SIGNAL PROCESSING
# ==============================================================================

def computeFft(signalData):
    """Standard FFT — returns frequencies, magnitudes, and raw spectrum."""
    spectrum = np.fft.rfft(signalData)
    frequencies = np.fft.rfftfreq(len(signalData), timeStep)
    magnitudes = np.abs(spectrum) / len(signalData)

    return frequencies, magnitudes, spectrum


def computeCepstrum(signalData):
    """
    Power Cepstrum — strips out the pulse shape and leaves clean spikes
    at echo delay times. Basically turns frequency ripples into distances.
    """
    spectrum = np.fft.rfft(signalData)

    # 1e-20 to avoid log(0)
    logPower = np.log(np.abs(spectrum) ** 2 + 1e-20)
    cepstrum = np.abs(np.fft.irfft(logPower)) ** 2

    quefrencies = np.arange(len(cepstrum)) * timeStep
    return quefrencies, cepstrum


def computeContinuousWaveletTransform(signalData, minFreq=5, maxFreq=300, numFreqBins=200, centerFreqParam=6.0):
    """
    CWT with Morlet wavelet — gives us a time-frequency heatmap
    so we can see which frequencies show up and when.
    """
    totalSamples = len(signalData)
    analysisFreqs = np.linspace(minFreq, maxFreq, numFreqBins)
    scales = centerFreqParam / (2 * np.pi * analysisFreqs)

    signalFft = np.fft.fft(signalData)
    angularFreqs = 2 * np.pi * np.fft.fftfreq(totalSamples, timeStep)

    powerHeatmap = np.zeros((numFreqBins, totalSamples))

    # Convolution in frequency domain (much faster than time domain)
    for i, scale in enumerate(scales):
        waveletFft = np.pi ** (-0.25) * np.exp(-0.5 * (scale * angularFreqs - centerFreqParam) ** 2)
        waveletFft[angularFreqs < 0] = 0

        waveletTransform = np.fft.ifft(signalFft * np.sqrt(scale) * np.conj(waveletFft))
        powerHeatmap[i] = np.abs(waveletTransform) ** 2

    return powerHeatmap, analysisFreqs


def computeSpectralChange(baselineSignal, currentSignal):
    """
    Diffs today's recording against a known-good baseline.
    Known features cancel out; only new damage shows up.
    """
    freqs1, _, spec1 = computeFft(baselineSignal)
    freqs2, _, spec2 = computeFft(currentSignal)

    power1 = np.abs(spec1) ** 2
    power2 = np.abs(spec2) ** 2
    powerDifference = power2 - power1

    # Ratio of new anomaly energy vs baseline energy
    energyRatio = np.sum(powerDifference ** 2) / np.sum(power1 ** 2 + 1e-20)

    normalizedDifference = powerDifference / (np.max(np.abs(powerDifference)) + 1e-20)
    return freqs1, normalizedDifference, energyRatio


def calculateCrossCorrelation(signal1, signal2):
    """
    Slides two sensor recordings against each other to find the
    time offset where they best align — gives leak position between sensors.
    """
    totalLength = len(signal1)
    correlation = np.correlate(signal1, signal2, mode="full")

    # Normalize so peak = 1.0
    correlation /= np.sqrt(np.sum(signal1 ** 2) * np.sum(signal2 ** 2) + 1e-20)

    lagTimes = (np.arange(len(correlation)) - (totalLength - 1)) * timeStep
    return lagTimes, correlation

# ==============================================================================
# 4. TEST SCENARIOS
# ==============================================================================

# (distance_m, reflection_strength)
# Positive = wall/dead-end bounce, Negative = leak/split (pressure drop)

testScenarios = {
    "Clean Pipe": {
        "description": "500m pipe, dead end only",
        "reflectors": [
            (500, 0.8),
        ],
    },
    "Cracked Pipe": {
        "description": "Crack at 120m",
        "reflectors": [
            (120, -0.20),
            (500, 0.8),
        ],
    },
    "Illegal Connection": {
        "description": "T-junction at 200m, 30m secret branch",
        "reflectors": [
            (200, -0.25),   # Split point
            (215, 0.18),    # Dead end of branch (equivalent round-trip delay)
            (500, 0.8),
        ],
    },
    "Multiple Defects": {
        "description": "Crack at 80m + illegal connection at 250m",
        "reflectors": [
            (80, -0.15),
            (250, -0.22),
            (270, 0.16),
            (500, 0.8),
        ],
    },
}

# ==============================================================================
# 5. PLOTTING
# ==============================================================================

def plotTimeDomainSignals():
    """Raw pressure waveforms for each scenario."""
    fig, axes = plt.subplots(len(testScenarios), 1, figsize=(14, 3 * len(testScenarios)), sharex=True)
    colors = ["#1976D2", "#D32F2F", "#FF9800", "#7B1FA2"]

    for ax, (name, data), col in zip(axes, testScenarios.items(), colors):
        signal = buildSignal(data["reflectors"])
        ax.plot(timeAxis * 1000, signal, color=col, lw=0.8)
        ax.set_ylabel("Pressure")
        ax.set_title(f"{name}: {data['description']}", fontweight="bold", fontsize=11)
        ax.grid(True, alpha=0.2)

        for distance, reflectionStrength in data["reflectors"]:
            echoDelay = 2 * distance / waveSpeed
            if echoDelay < signalDuration:
                label = f"Dist={distance}m\nStrength={reflectionStrength:+.2f}\nDelay={echoDelay*1000:.1f}ms"
                ax.axvline(20 + echoDelay * 1000, color="gray", ls="--", alpha=0.5)
                yPos = reflectionStrength * 0.5 if abs(reflectionStrength) > 0.1 else 0.3
                ax.annotate(label, xy=(20 + echoDelay * 1000, yPos), fontsize=8, ha="center",
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    axes[-1].set_xlabel("Time (milliseconds)")
    plt.tight_layout()
    plt.savefig(f"{outputFolder}/jalrakshaTimeDomain.png", dpi=150, bbox_inches="tight")
    plt.close()


def plotFftComparison():
    """FFT spectra + transfer function showing echo-induced ripples."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    colors = ["#1976D2", "#D32F2F", "#FF9800", "#7B1FA2"]

    ax = axes[0]
    for (name, data), col in zip(testScenarios.items(), colors):
        signal = buildSignal(data["reflectors"])
        freqs, mag, _ = computeFft(signal)
        ax.plot(freqs, mag, color=col, lw=0.8, alpha=0.8, label=name)

    ax.set_xlim(0, 400)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("FFT Magnitude Spectra - All Scenarios", fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # Transfer function: cracked / clean — ripples reveal the echo
    ax = axes[1]
    cleanSignal = buildSignal(testScenarios["Clean Pipe"]["reflectors"], randomSeed=42)
    crackSignal = buildSignal(testScenarios["Cracked Pipe"]["reflectors"], randomSeed=42)
    _, _, cleanSpec = computeFft(cleanSignal)
    _, _, crackSpec = computeFft(crackSignal)

    transferFunction = np.abs(crackSpec) / (np.abs(cleanSpec) + 1e-10)
    hFrequencies = np.fft.rfftfreq(numSamples, timeStep)

    ax.plot(hFrequencies, transferFunction, color="#D32F2F", lw=0.8)
    ax.set_xlim(0, 400)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Transfer Function (Crack / Clean)")
    ax.set_title("Transfer Function - Rhythmic ripples from the crack echo", fontweight="bold")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"{outputFolder}/jalrakshaFftSpectra.png", dpi=150, bbox_inches="tight")
    plt.close()


def plotCepstrum():
    """Cepstrum — frequency ripples converted to distance peaks."""
    fig, axes = plt.subplots(len(testScenarios), 1, figsize=(14, 3 * len(testScenarios)), sharex=True)
    colors = ["#1976D2", "#D32F2F", "#FF9800", "#7B1FA2"]

    for ax, (name, data), col in zip(axes, testScenarios.items(), colors):
        signal = buildSignal(data["reflectors"])
        quefrencies, cepstrum = computeCepstrum(signal)

        # Quefrency -> distance
        distances = quefrencies * waveSpeed / 2.0

        validRange = distances < 600
        ax.plot(distances[validRange], cepstrum[validRange], color=col, lw=1.0)
        ax.set_ylabel("Cepstrum Magnitude")
        ax.set_title(f"{name}: Distance peaks from cepstrum", fontweight="bold")
        ax.grid(True, alpha=0.2)

        for distance, reflectionStrength in data["reflectors"]:
            ax.axvline(distance, color="gray", ls="--", alpha=0.5)
            yTarget = ax.get_ylim()[1] * 0.8 if ax.get_ylim()[1] > 0 else 0.1
            ax.annotate(f"{distance}m", xy=(distance, yTarget), fontsize=9, ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="lightyellow", ec="gray", alpha=0.8))

    axes[-1].set_xlabel("Distance (meters)")
    plt.tight_layout()
    plt.savefig(f"{outputFolder}/jalrakshaCepstrum.png", dpi=150, bbox_inches="tight")
    plt.close()


def plotCwtHeatmaps():
    """CWT heatmaps — time vs frequency for each scenario."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for ax, (name, data) in zip(axes, testScenarios.items()):
        signal = buildSignal(data["reflectors"])
        powerMap, analysisFreqs = computeContinuousWaveletTransform(signal, minFreq=5, maxFreq=300, numFreqBins=150)

        # dB scale so weak echoes are still visible
        powerDecibels = 10 * np.log10(powerMap / (powerMap.max() + 1e-20) + 1e-12)
        powerDecibels = np.clip(powerDecibels, -40, 0)

        img = ax.pcolormesh(timeAxis * 1000, analysisFreqs, powerDecibels, cmap="magma", shading="auto", vmin=-40, vmax=0)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"Wavelet Heatmap: {name}", fontweight="bold", fontsize=11)

        for distance, _ in data["reflectors"]:
            echoDelay = 2 * distance / waveSpeed
            if echoDelay < signalDuration:
                ax.axvline(20 + echoDelay * 1000, color="cyan", ls="--", alpha=0.7, lw=1)
                ax.text(20 + echoDelay * 1000 + 2, analysisFreqs[-1] * 0.95, f"{distance}m", color="cyan", fontsize=9, fontweight="bold")

        plt.colorbar(img, ax=ax, label="Power (dB)", shrink=0.8)

    for ax in axes[2:]:
        ax.set_xlabel("Time (milliseconds)")

    plt.tight_layout()
    plt.savefig(f"{outputFolder}/jalrakshaCwtHeatmaps.png", dpi=150, bbox_inches="tight")
    plt.close()


def plotSpectralChangeComparison():
    """Baseline vs current — diffs out known features, highlights new damage."""
    baselineSignal = buildSignal(testScenarios["Clean Pipe"]["reflectors"], randomSeed=42)
    currentSignal = buildSignal(testScenarios["Cracked Pipe"]["reflectors"], randomSeed=43)

    freqs, deltaNormalized, energyRatio = computeSpectralChange(baselineSignal, currentSignal)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    _, baselineMag, _ = computeFft(baselineSignal)
    axes[0].plot(freqs, baselineMag, color="#1976D2", lw=0.8)
    axes[0].set_xlim(0, 400)
    axes[0].set_title("Baseline (Healthy Pipe)", fontweight="bold")

    _, currentMag, _ = computeFft(currentSignal)
    axes[1].plot(freqs, currentMag, color="#D32F2F", lw=0.8)
    axes[1].set_xlim(0, 400)
    axes[1].set_title("Current Recording (Crack at 120m)", fontweight="bold")

    axes[2].fill_between(freqs, 0, deltaNormalized, where=(deltaNormalized > 0), color="#D32F2F", alpha=0.5, label="Energy increased")
    axes[2].fill_between(freqs, 0, deltaNormalized, where=(deltaNormalized < 0), color="#1976D2", alpha=0.5, label="Energy decreased")
    axes[2].set_xlim(0, 400)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_title(f"Spectral Difference | Anomaly Energy Ratio = {energyRatio:.4f}", fontweight="bold")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{outputFolder}/jalrakshaSpectralChange.png", dpi=150, bbox_inches="tight")
    plt.close()


def runAnalysisPipeline():
    """Run all analyses and save plots."""
    print("=" * 70)
    print("  JALRAKSHA - PIPE INSPECTION ANALYSIS SUMMARY")
    print("=" * 70)

    print(f"\n  Wave speed  : {waveSpeed} m/s")
    print(f"  Sample rate : {sampleRate} Hz")
    print(f"  Duration    : {signalDuration} s")
    print(f"  Max freq    : {sampleRate / 2} Hz\n")

    print("Generating charts...")
    plotTimeDomainSignals()
    print("  [done] Time domain")

    plotFftComparison()
    print("  [done] FFT spectra")

    plotCepstrum()
    print("  [done] Cepstrum")

    plotCwtHeatmaps()
    print("  [done] CWT heatmaps")

    plotSpectralChangeComparison()
    print("  [done] Spectral change")

    print(f"\nAll plots saved to {outputFolder}")
    print("=" * 70)


if __name__ == "__main__":
    runAnalysisPipeline()
