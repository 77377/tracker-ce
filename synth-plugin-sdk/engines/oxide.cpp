/**
 * OXIDE — Open-Source Sample-Slot Reference Synth Plugin (.psyn)
 *
 * Focused on moody, unstable, tape-degraded dark electronic pads and distorted
 * atmospheric textures. Designed as a clean C++20 CustomSynthVoice SDK reference
 * demonstrating:
 *   1. SampleSlot registration (`--has-sample-slots 1`) with safe bounds checks
 *      and an internal dark-pad tape-oscillator fallback when no WAV is loaded.
 *   2. 4-point cubic Hermite fractional sample interpolation for zipper-free
 *      pitch modulation under dual-rate tape Wow & Flutter.
 *   3. Nonlinear Tape Bias slew-rate limiting and asymmetric preamp soft-clipping.
 *   4. Zero-Delay Feedback (TPT) Sallen-Key ("MS-20 / Polivoks") resonant filter
 *      with back-to-back diode clipping in the feedback loop, LP-to-BP morphing,
 *      and power-supply Rail Sag.
 *   5. Inverse-envelope Dust / Crush degradation so long pad tails dissolve into
 *      gritty, low-rate quantization texture as they decay.
 *
 * Build:
 *   make -C synth-plugin-sdk
 *
 * SD Installation:
 *   - Copy synth-plugin-sdk/build/OXIDE.psyn to /Synths/OXIDE.psyn
 *     (or /System/Synths/OXIDE.psyn on Tracker CE).
 *   - Place your own .wav pad/texture samples in /System/Synths/Samples/OXIDE/
 *     (or /Samples/OXIDE/ on Polyend Synth) and load them via the Tape Sample slot.
 */

#include "psyn/psyn_cpp_bridge.h"
#include "PolySynth/sdk/SynthVoiceSDK.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace polysynth
{

namespace
{

/// Parameter IDs organized cleanly into three 6-knob Tracker pages (18 params total).
enum class OxideParamId : int
{
    // Page 1: Tape / Sample
    kSampleTune = 0,
    kStartOffset,
    kWowDepth,
    kFlutterRate,
    kTapeBiasSlew,
    kPreampGain,

    // Page 2: Sallen-Key Filter
    kFilterCutoff,
    kFilterResonance,
    kRailSag,
    kFilterEnvAmount,
    kLpBpMorph,
    kDustCrush,

    // Page 3: Envelopes & Drift
    kPadAttack,
    kPadRelease,
    kFilterAttack,
    kFilterDecay,
    kDriftLfo,
    kVelToDrive,
};

using sdk::fastPow2;
using sdk::fastSine;

/// Wrap phase into [0, 1).
inline float wrapPhase01(float x)
{
    if (x >= 1.0f)
    {
        x -= static_cast<float>(static_cast<int>(x));
    }
    else if (x < 0.0f)
    {
        x += 1.0f - static_cast<float>(static_cast<int>(x));
    }
    return x;
}

/// Fast rational tanh approximation accurate on [-3, 3], saturating smoothly to +/-1.
inline float fastTanh(float x)
{
    const float xc = std::clamp(x, -3.0f, 3.0f);
    const float x2 = xc * xc;
    return xc * (27.0f + x2) / (27.0f + 9.0f * x2);
}

/// Asymmetric preamp soft-clipper introducing warm even-order harmonics like an
/// overdriven discrete analog tape preamp. Follow with a DC blocker.
inline float asymmetricPreampClip(float x)
{
    // Mild positive-half bias creates asymmetric transfer curve
    const float bias = (x > 0.0f) ? (0.14f * x * x) : (-0.045f * x * x);
    return fastTanh(x + bias);
}

/// Back-to-back silicon/germanium diode feedback clipper for Sallen-Key resonance.
/// Linear near zero so self-oscillation starts cleanly, then clamps aggressively
/// with gritty odd/even overtones as feedback builds.
inline float diodeFeedbackClip(float x)
{
    constexpr float kKnee = 0.65f;
    const float ax = std::fabs(x);
    if (ax <= kKnee)
    {
        return x;
    }
    const float excess = ax - kKnee;
    // Slight asymmetry between opposing diodes for raw Polivoks/MS-20 character
    const float asymScale = (x > 0.0f) ? 1.0f : 0.92f;
    const float compressed = kKnee + (excess / (1.0f + excess * 2.2f)) * 0.45f * asymScale;
    return (x > 0.0f) ? compressed : -compressed;
}

/// Fast tan(pi * x) approximation for TPT filter warping, valid for x in [0, 0.45].
inline float fastTanPi(float x)
{
    const float xc = std::clamp(x, 0.0002f, 0.44f);
    const float s = fastSine(xc * 0.5f);         // sin(pi * xc)
    const float c = fastSine(0.25f - xc * 0.5f); // cos(pi * xc)
    return s / std::max(0.05f, c);
}

/// Safely read a mono-summed normalized sample frame [-1, +1] with modular wraparound.
inline float readSampleFrameWrapped(const sample_store_t* data,
                                    uint32_t numFrames,
                                    int channels,
                                    int32_t frameIdx)
{
    const int32_t n = static_cast<int32_t>(numFrames);
    int32_t idx = frameIdx % n;
    if (idx < 0)
    {
        idx += n;
    }
    constexpr float kInvInt16 = 1.0f / 32768.0f;
    if (channels >= 2)
    {
        const uint32_t base = static_cast<uint32_t>(idx) * static_cast<uint32_t>(channels);
        return (static_cast<float>(data[base]) + static_cast<float>(data[base + 1])) *
               (0.5f * kInvInt16);
    }
    return static_cast<float>(data[static_cast<uint32_t>(idx)]) * kInvInt16;
}

/// 4-point cubic Hermite (Catmull-Rom) fractional interpolation.
/// Eliminates zipper noise during continuous Wow/Flutter/Drift pitch modulation.
/// Takes split integer frame index + fractional offset t in [0, 1) so Cortex-M7
/// stays 100% in hardware single-precision VFPv5-sp-d16 with full precision on
/// arbitrarily long samples.
inline float interpolateHermite4(const sample_store_t* data,
                                 uint32_t numFrames,
                                 int channels,
                                 uint32_t frameIdx,
                                 float t)
{
    const int32_t i0 = static_cast<int32_t>(frameIdx);

    const float ym1 = readSampleFrameWrapped(data, numFrames, channels, i0 - 1);
    const float y0 = readSampleFrameWrapped(data, numFrames, channels, i0);
    const float y1 = readSampleFrameWrapped(data, numFrames, channels, i0 + 1);
    const float y2 = readSampleFrameWrapped(data, numFrames, channels, i0 + 2);

    const float c0 = y0;
    const float c1 = 0.5f * (y1 - ym1);
    const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
    const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);

    return ((c3 * t + c2) * t + c1) * t + c0;
}

/// Compute 1-pole exponential envelope coefficient from time in seconds (to ~99.3% target).
inline float timeToExpCoeff(float timeSec, float sampleRate)
{
    const float clamped = std::max(0.002f, timeSec);
    return 1.0f - fastPow2(-1.4426950f * 5.0f / (clamped * sampleRate));
}

} // namespace

class OxideSynthVoice : public sdk::CustomSynthVoice<OxideSynthVoice, OxideParamId>
{
  public:
    explicit OxideSynthVoice(int voiceIdx = 0)
      : voiceIndex(voiceIdx)
    {
        // Decorrelate per-voice tape transport & drift phases so polyphonic chords
        // bloom organically across the stereo field.
        const float seedOffset = static_cast<float>(voiceIdx & 7) * 0.137f;
        wowPhaseA = wrapPhase01(0.11f + seedOffset);
        wowPhaseB = wrapPhase01(0.47f + seedOffset * 1.618f);
        flutterPhase = wrapPhase01(0.29f + seedOffset * 2.31f);
        driftPhase = wrapPhase01(0.07f + seedOffset * 1.19f);
        noiseState = 0x51A7C3E1u ^ (static_cast<uint32_t>(voiceIdx + 1) * 0x9E3779B9u);
    }

    bool isActive() final { return padEnvStage != PadEnvStage::kIdle; }

    void tickIdle(const InstrumentVoiceContext& /*ctx*/) final
    {
        const float blockDt = static_cast<float>(kAudioBufferSize) / sdk::kSampleRate;
        wowPhaseA = wrapPhase01(wowPhaseA + 0.43f * blockDt);
        wowPhaseB = wrapPhase01(wowPhaseB + 0.71f * blockDt);
        flutterPhase = wrapPhase01(flutterPhase + flutterRateHz * blockDt);
        driftPhase = wrapPhase01(driftPhase + 0.17f * blockDt);
    }

    void reset() final
    {
        padEnvStage = PadEnvStage::kIdle;
        padEnv = 0.0f;
        filterEnvStage = FilterEnvStage::kIdle;
        filterEnv = 0.0f;
        slewState = 0.0f;
        dcPrevIn = 0.0f;
        dcPrevOut = 0.0f;
        sagEnv = 0.0f;
        skS1 = 0.0f;
        skS2 = 0.0f;
        crushHoldCounter = 0;
        crushHeldSample = 0.0f;
        std::fill(lastGraphSamples.begin(), lastGraphSamples.end(), 0.0f);
    }

    void onNoteOn(const InstrumentVoiceContext& /*ctx*/,
                  note_t note,
                  float velocity,
                  bool isLegatoStep) final
    {
        activeNote = static_cast<float>(note);
        noteVelocity = std::clamp(velocity, 0.0f, 1.0f);

        if (!isLegatoStep || padEnvStage == PadEnvStage::kIdle ||
            padEnvStage == PadEnvStage::kRelease)
        {
            padEnvStage = PadEnvStage::kAttack;
            filterEnvStage = FilterEnvStage::kAttack;

            // Position sample playhead at Start Offset (with safe bounds clamping)
            const Sample* sample = getActiveSample();
            if (sample != nullptr)
            {
                const int ch = std::max(1, sample->format.channels);
                const uint32_t numFrames = static_cast<uint32_t>(sample->data.size()) /
                                           static_cast<uint32_t>(ch);
                const float startPos =
                  startOffset * static_cast<float>(std::max<uint32_t>(1u, numFrames));
                const uint32_t whole = static_cast<uint32_t>(startPos);
                sampleFrameIdx = (numFrames > 0u) ? (whole % numFrames) : 0u;
                sampleFrac = startPos - static_cast<float>(whole);
            }
            else
            {
                sampleFrameIdx = 0u;
                sampleFrac = 0.0f;
                fallbackPhaseA = wrapPhase01(startOffset * 0.5f);
                fallbackPhaseB = wrapPhase01(startOffset * 0.5f + 0.33f);
                fallbackSubPhase = 0.0f;
            }
        }
    }

    void onNoteOff(const InstrumentVoiceContext& /*ctx*/, note_t /*note*/) final
    {
        if (padEnvStage != PadEnvStage::kIdle)
        {
            padEnvStage = PadEnvStage::kRelease;
            filterEnvStage = FilterEnvStage::kRelease;
        }
    }

    void renderVoiceAudio(const InstrumentVoiceContext& ctx, AudioBufferStereoRef outputBuffer) final
    {
        auto outLeft = outputBuffer[0];
        auto outRight = outputBuffer[1];

        if (padEnvStage == PadEnvStage::kIdle)
        {
            tickIdle(ctx);
            std::fill(outLeft.begin(), outLeft.end(), 0.0f);
            std::fill(outRight.begin(), outRight.end(), 0.0f);
            std::fill(lastGraphSamples.begin(), lastGraphSamples.end(), 0.0f);
            return;
        }

        const float sr = sdk::kSampleRate;
        const float invSr = 1.0f / sr;

        // Inspect loaded SampleSlot 0 ("Tape Sample") safely once per audio block
        const Sample* sample = getActiveSample();
        const sample_store_t* sampleData = nullptr;
        uint32_t numFrames = 0;
        int sampleChannels = 1;
        float baseSampleStep = 1.0f;

        const float tunedNote = activeNote + sampleTuneSemitones + pitchBendSemitones;

        if (sample != nullptr)
        {
            sampleChannels = std::max(1, sample->format.channels);
            numFrames = static_cast<uint32_t>(sample->data.size()) /
                        static_cast<uint32_t>(sampleChannels);
            if (numFrames >= 2u)
            {
                sampleData = sample->data.data();
                if (sampleFrameIdx >= numFrames)
                {
                    sampleFrameIdx %= numFrames;
                }
                const float srcSr = (sample->format.sampleRate > 0)
                                      ? static_cast<float>(sample->format.sampleRate)
                                      : sr;
                const float semiFromRoot = tunedNote - static_cast<float>(sample->basePitch);
                baseSampleStep = (srcSr * invSr) * fastPow2(semiFromRoot * (1.0f / 12.0f));
            }
        }

        // Fallback dark-pad oscillator base frequency when no sample is loaded
        const float fallbackBaseFreq =
          std::clamp(8.1757989f * fastPow2(tunedNote * (1.0f / 12.0f)), 18.0f, 12000.0f);

        // Hoist per-block envelope coefficients
        const float padAttackCoeff = timeToExpCoeff(padAttackSec, sr);
        const float padReleaseCoeff = timeToExpCoeff(padReleaseSec, sr);
        const float filtAttackCoeff = timeToExpCoeff(filterAttackSec, sr);
        const float filtDecayCoeff = timeToExpCoeff(filterDecaySec, sr);

        // Dual-rate tape Wow & Flutter phase increments and depths
        const float wowIncA = 0.43f * invSr;
        const float wowIncB = 0.71f * invSr;
        const float flutterInc = flutterRateHz * invSr;
        const float driftInc = 0.17f * invSr;

        // Wow gives slow pitch drift up to +/- 0.80 st; Flutter adds faster warble
        const float wowDepthSemi = wowDepth * 0.80f;
        const float flutterDepthSemi = wowDepth * 0.24f;
        const float driftPitchSemi = driftLfo * 0.16f;

        // Tape Bias (Slew-Rate Limiter): 0% = transparent (2.0), 100% = heavy smearing (0.014)
        const bool slewActive = (tapeBiasSlew > 0.005f);
        const float maxSlewPerSample =
          slewActive ? (2.0f * fastPow2(-7.15f * tapeBiasSlew)) : 4.0f;

        // Asymmetric Preamp Gain + Velocity -> Drive modulation (0..+24 dB base + up to +12 dB vel)
        const float totalDriveDb = preampGainDb + (velToDrive * noteVelocity * 12.0f);
        const float preampLinearGain = fastPow2(totalDriveDb * (1.0f / 6.0206f));
        // Gentle output makeup compensation so driving the preamp stays musical in polyphony
        const float preampMakeup = 1.0f / (1.0f + 0.18f * (preampLinearGain - 1.0f));

        // Sallen-Key filter parameters
        // Resonance k in [0.0, 3.15]: self-oscillates around ~65% and howls with diode clipping above
        const float skK = filterResonance * 3.15f;
        const float morphBp = std::clamp(lpBpMorph, 0.0f, 1.0f);
        const float morphLp = 1.0f - morphBp;
        const float filterEnvOctaves = filterEnvAmount * 4.5f;
        const float railSagOctaves = railSag * 2.6f;

        // Power-supply Rail Sag envelope follower (fast droop ~5 ms, slower recovery ~85 ms)
        const float sagAttackCoeff = 1.0f - fastPow2(-1.4426950f / (0.005f * sr));
        const float sagReleaseCoeff = 1.0f - fastPow2(-1.4426950f / (0.085f * sr));

        const bool dustActive = (dustCrush > 0.005f);

        // Subtle per-voice stereo pan base modulated by Drift LFO for wide atmospheric pads
        const float voicePanBase =
          ((voiceIndex & 1) == 0 ? -1.0f : 1.0f) * (0.12f + 0.06f * static_cast<float>(voiceIndex & 3));

        for (size_t i = 0; i < outLeft.size(); ++i)
        {
            // -----------------------------------------------------------------
            // 1. Pad Amp Envelope (Attack -> Sustain -> Release)
            // -----------------------------------------------------------------
            switch (padEnvStage)
            {
                case PadEnvStage::kAttack:
                    padEnv += (1.02f - padEnv) * padAttackCoeff;
                    if (padEnv >= 1.0f)
                    {
                        padEnv = 1.0f;
                        padEnvStage = PadEnvStage::kSustain;
                    }
                    break;
                case PadEnvStage::kSustain:
                    padEnv = 1.0f;
                    break;
                case PadEnvStage::kRelease:
                    padEnv -= padEnv * padReleaseCoeff;
                    if (padEnv <= 0.00025f)
                    {
                        padEnv = 0.0f;
                        padEnvStage = PadEnvStage::kIdle;
                    }
                    break;
                case PadEnvStage::kIdle:
                    outLeft[i] = 0.0f;
                    outRight[i] = 0.0f;
                    lastGraphSamples[i] = 0.0f;
                    continue;
            }

            // -----------------------------------------------------------------
            // 2. Filter Envelope (Attack -> Decay -> Release)
            // -----------------------------------------------------------------
            switch (filterEnvStage)
            {
                case FilterEnvStage::kAttack:
                    filterEnv += (1.02f - filterEnv) * filtAttackCoeff;
                    if (filterEnv >= 1.0f)
                    {
                        filterEnv = 1.0f;
                        filterEnvStage = FilterEnvStage::kDecay;
                    }
                    break;
                case FilterEnvStage::kDecay:
                case FilterEnvStage::kRelease:
                    filterEnv -= filterEnv * filtDecayCoeff;
                    if (filterEnv < 0.0001f)
                    {
                        filterEnv = 0.0f;
                        filterEnvStage = FilterEnvStage::kIdle;
                    }
                    break;
                case FilterEnvStage::kIdle:
                    filterEnv = 0.0f;
                    break;
            }

            // -----------------------------------------------------------------
            // 3. Dual-Rate Tape Wow, Flutter & Organic Drift LFO
            // -----------------------------------------------------------------
            wowPhaseA += wowIncA;
            if (wowPhaseA >= 1.0f) wowPhaseA -= 1.0f;
            wowPhaseB += wowIncB;
            if (wowPhaseB >= 1.0f) wowPhaseB -= 1.0f;
            flutterPhase += flutterInc;
            if (flutterPhase >= 1.0f) flutterPhase -= 1.0f;
            driftPhase += driftInc;
            if (driftPhase >= 1.0f) driftPhase -= 1.0f;

            // Combine two incommensurate sines for non-repeating analog capstan drift
            const float wowSig = 0.65f * fastSine(wowPhaseA) + 0.35f * fastSine(wowPhaseB);
            const float flutterSig = fastSine(flutterPhase);
            const float driftSig = fastSine(driftPhase);

            const float pitchModSemi =
              (wowSig * wowDepthSemi) + (flutterSig * flutterDepthSemi) + (driftSig * driftPitchSemi);
            const float pitchMult = fastPow2(pitchModSemi * (1.0f / 12.0f));

            // -----------------------------------------------------------------
            // 4. Sample Slot 4-Point Hermite Playback (with Internal Fallback)
            // -----------------------------------------------------------------
            float rawSig = 0.0f;
            if (sampleData != nullptr)
            {
                rawSig = interpolateHermite4(
                  sampleData, numFrames, sampleChannels, sampleFrameIdx, sampleFrac);
                sampleFrac += baseSampleStep * pitchMult;
                if (sampleFrac >= 1.0f)
                {
                    const uint32_t adv = static_cast<uint32_t>(sampleFrac);
                    sampleFrac -= static_cast<float>(adv);
                    sampleFrameIdx += adv;
                    if (sampleFrameIdx >= numFrames)
                    {
                        sampleFrameIdx %= numFrames;
                    }
                }
            }
            else
            {
                // Clean fallback: moody detuned dark-tape dual-saw + sub triangle
                // so the engine plays rich pads even before a .wav sample is loaded.
                const float dtA = fallbackBaseFreq * pitchMult * invSr;
                const float dtB = dtA * 1.0055f; // ~9.5 cents warm chorus detune
                const float dtSub = dtA * 0.5f;

                fallbackPhaseA += dtA;
                if (fallbackPhaseA >= 1.0f) fallbackPhaseA -= 1.0f;
                fallbackPhaseB += dtB;
                if (fallbackPhaseB >= 1.0f) fallbackPhaseB -= 1.0f;
                fallbackSubPhase += dtSub;
                if (fallbackSubPhase >= 1.0f) fallbackSubPhase -= 1.0f;

                const float sawA = 2.0f * fallbackPhaseA - 1.0f;
                const float sawB = 2.0f * fallbackPhaseB - 1.0f;
                const float triSub = (fallbackSubPhase < 0.5f) ? (fallbackSubPhase * 4.0f - 1.0f)
                                                               : (3.0f - fallbackSubPhase * 4.0f);
                rawSig = (0.34f * sawA + 0.34f * sawB + 0.32f * triSub) * 0.85f;
            }

            // -----------------------------------------------------------------
            // 5. Tape Bias (Nonlinear Slew-Rate Limiter)
            // -----------------------------------------------------------------
            float biasedSig = rawSig;
            if (slewActive)
            {
                const float delta = rawSig - slewState;
                if (delta > maxSlewPerSample)
                {
                    slewState += maxSlewPerSample;
                }
                else if (delta < -maxSlewPerSample)
                {
                    slewState -= maxSlewPerSample;
                }
                else
                {
                    slewState = rawSig;
                }
                biasedSig = slewState;
            }
            else
            {
                slewState = rawSig;
            }

            // -----------------------------------------------------------------
            // 6. Asymmetric Preamp Soft-Clipper + 1-Pole DC Blocker
            // -----------------------------------------------------------------
            const float preClipped = asymmetricPreampClip(biasedSig * preampLinearGain) * preampMakeup;
            const float preampOut = preClipped - dcPrevIn + 0.9985f * dcPrevOut;
            dcPrevIn = preClipped;
            dcPrevOut = preampOut;

            // -----------------------------------------------------------------
            // 7. Power-Supply Rail Sag Envelope Follower
            // -----------------------------------------------------------------
            const float absSignal = std::fabs(preampOut);
            const float sagCoeff = (absSignal > sagEnv) ? sagAttackCoeff : sagReleaseCoeff;
            sagEnv += (absSignal - sagEnv) * sagCoeff;

            // -----------------------------------------------------------------
            // 8. Starved-Rail Sallen-Key ("MS-20 / Polivoks") Filter
            //    Dual TPT lowpass stages with back-to-back diode feedback clipping
            //    and smooth LP <-> BP morphing.
            // -----------------------------------------------------------------
            const float cutoffOctaveMod =
              (filterEnv * filterEnvOctaves) + (driftSig * driftLfo * 0.85f) -
              (sagEnv * railSagOctaves);
            const float effCutoff =
              std::clamp(filterCutoffHz * fastPow2(cutoffOctaveMod), 30.0f, 16500.0f);

            const float g = fastTanPi(effCutoff * invSr);
            const float G = g / (1.0f + g);
            const float oneMinusG = 1.0f - G;

            // Exact zero-delay feedback estimate of bandpass node (y1 - y2)
            const float denom = std::max(0.15f, 1.0f - skK * G * oneMinusG);
            const float bpEstimate =
              (oneMinusG * (G * preampOut + oneMinusG * skS1 - skS2)) / denom;

            // Non-linear back-to-back diode clipper inside the resonant feedback path
            const float feedback = skK * diodeFeedbackClip(bpEstimate);
            const float filterIn = preampOut + feedback;

            // Stage 1 TPT lowpass integrator
            const float v1 = (filterIn - skS1) * G;
            const float y1 = v1 + skS1;
            skS1 = std::clamp(y1 + v1, -4.0f, 4.0f);

            // Stage 2 TPT lowpass integrator
            const float v2 = (y1 - skS2) * G;
            const float y2 = v2 + skS2;
            skS2 = std::clamp(y2 + v2, -4.0f, 4.0f);

            const float lpOut = y2;
            const float bpOut = (y1 - y2) * 1.75f;
            float filtered = lpOut * morphLp + bpOut * morphBp;

            // Subtle supply-rail choke compression under heavy Rail Sag
            if (railSag > 0.01f)
            {
                filtered /= (1.0f + sagEnv * railSag * 0.45f);
            }

            // -----------------------------------------------------------------
            // 9. Inverse-Envelope Dust / Crush Tail Degradation
            //    As padEnv decays toward 0, tails dissolve into lo-fi quantization
            //    and sparse vinyl/tape dust grit.
            // -----------------------------------------------------------------
            float postDust = filtered;
            if (dustActive)
            {
                const float tailFactor = 1.0f - padEnv;
                const float effCrush = dustCrush * (0.20f + 0.80f * tailFactor);

                const int decimateFactor =
                  1 + static_cast<int>(effCrush * effCrush * 18.0f);
                const float bits = std::clamp(13.0f - effCrush * 9.5f, 3.2f, 13.0f);
                const float quantSteps = fastPow2(bits - 1.0f);
                const float invQuantSteps = 1.0f / quantSteps;

                if (++crushHoldCounter >= decimateFactor)
                {
                    crushHoldCounter = 0;
                    // Add subtle tape dust/hiss before quantization so decaying tails shimmer
                    const float dustNoise = nextNoiseFloat() * (0.018f * effCrush);
                    const float qIn = filtered + dustNoise;
                    crushHeldSample = std::round(qIn * quantSteps) * invQuantSteps;
                }
                postDust = crushHeldSample;
            }

            // -----------------------------------------------------------------
            // 10. Amp Envelope, Velocity Scaling & Gentle Stereo Drift Spread
            // -----------------------------------------------------------------
            const float velAmp = 0.55f + 0.45f * noteVelocity;
            const float monoSample = std::clamp(postDust * padEnv * velAmp * 0.58f, -1.0f, 1.0f);

            const float pan = std::clamp(voicePanBase + driftSig * driftLfo * 0.35f, -0.65f, 0.65f);
            const float gainL = 0.7071f * (1.0f - pan * 0.5f);
            const float gainR = 0.7071f * (1.0f + pan * 0.5f);

            outLeft[i] = monoSample * gainL;
            outRight[i] = monoSample * gainR;
            lastGraphSamples[i] = monoSample;
        }
    }

    void renderVoiceAudio(const InstrumentVoiceContext& ctx,
                          [[maybe_unused]] std::optional<AudioBufferStereoRef> inputBuffer,
                          AudioBufferStereoRef outputBuffer,
                          std::span<AudioBufferRef> /*auxOutBuffer*/) final
    {
        renderVoiceAudio(ctx, outputBuffer);
    }

    void renderGraph(std::span<float> points) override
    {
        for (size_t i = 0; i < points.size(); ++i)
        {
            const size_t srcIdx =
              (i * lastGraphSamples.size()) / std::max<size_t>(1, points.size());
            points[i] = std::clamp(lastGraphSamples[srcIdx], -1.0f, 1.0f);
        }
    }

    static void randomizePatch(Patch& patch, uint32_t seed)
    {
        psyn::Rng rng(seed);
        auto set = [&](OxideParamId id, float val)
        { patch.setParamValue(*id, val, Patch::ParamChangeSource::kPatchAssign); };

        // Page 1: Tape / Sample (keep Sample Tune at musical octave/0 for in-key auditioning)
        set(OxideParamId::kSampleTune, static_cast<float>(rng.choice({ -12, 0, 0, 0, 12 })));
        set(OxideParamId::kStartOffset, rng.chance(0.55f) ? rng.range(0.0f, 0.45f) : 0.0f);
        set(OxideParamId::kWowDepth, rng.range(0.10f, 0.72f));
        set(OxideParamId::kFlutterRate, rng.expRange(3.5f, 22.0f));
        set(OxideParamId::kTapeBiasSlew, rng.range(0.10f, 0.80f));
        set(OxideParamId::kPreampGain, rng.range(2.0f, 18.0f));

        // Page 2: Sallen-Key Filter
        set(OxideParamId::kFilterCutoff, rng.expRange(220.0f, 7500.0f));
        set(OxideParamId::kFilterResonance, rng.range(0.15f, 0.82f));
        set(OxideParamId::kRailSag, rng.range(0.10f, 0.75f));
        set(OxideParamId::kFilterEnvAmount, rng.range(-0.55f, 0.85f));
        set(OxideParamId::kLpBpMorph,
            rng.chance(0.6f) ? rng.range(0.0f, 0.35f) : rng.range(0.35f, 1.0f));
        set(OxideParamId::kDustCrush, rng.range(0.08f, 0.70f));

        // Page 3: Envelopes & Drift
        set(OxideParamId::kPadAttack, rng.expRange(0.03f, 2.2f));
        set(OxideParamId::kPadRelease, rng.expRange(0.35f, 4.5f));
        set(OxideParamId::kFilterAttack, rng.expRange(0.02f, 2.0f));
        set(OxideParamId::kFilterDecay, rng.expRange(0.20f, 3.5f));
        set(OxideParamId::kDriftLfo, rng.range(0.15f, 0.75f));
        set(OxideParamId::kVelToDrive, rng.range(0.15f, 0.85f));
    }

    static void createMetadata(const Patch& /*patch*/, Patch::Metadata& metadata)
    {
        using namespace polysynth::sdk;

        metadata.params.resize(enumutil::EnumMax<OxideParamId>::value + 1);
        metadata.params.shrink_to_fit();

        if (paramHandlers.empty())
        {
            paramHandlers.resize(enumutil::EnumMax<OxideParamId>::value + 1);
        }

        // Register 1 SampleSlot ("Tape Sample") — requires --has-sample-slots 1 in psyn_builder.py
        metadata.sampleSlots.push_back({
          .displayName = "Tape Sample",
          .type = Patch::Metadata::SampleSlot::Type::kSample,
          .section = 0,
          .subsection = 0,
          .defaultSamplePath = "",
        });

        ParamHelper<OxideSynthVoice> helper(metadata, paramHandlers);

        // =====================================================================
        // Page 1: Tape / Sample (6 knobs + Tape Sample slot)
        // =====================================================================
        helper.addParam(
          *OxideParamId::kSampleTune,
          {
            .displayName = "Sample Tune",
            .defaultValue = 0.0f,
            .minValue = -24.0f,
            .maxValue = 24.0f,
            .midiCC = *MidiCCs::kOscParam0,
            .valueFormatter = createSemitoneFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val)
          { voice.sampleTuneSemitones = std::round(*val); });

        helper.addParam(
          *OxideParamId::kStartOffset,
          {
            .displayName = "Start Offset",
            .defaultValue = 0.0f,
            .minValue = 0.0f,
            .maxValue = 0.95f,
            .midiCC = *MidiCCs::kOscParam0 + 1,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.startOffset = *val; });

        helper.addParam(
          *OxideParamId::kWowDepth,
          {
            .displayName = "Wow Depth",
            .defaultValue = 0.22f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kOscParam0 + 2,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.wowDepth = *val; });

        helper.addParam(
          *OxideParamId::kFlutterRate,
          {
            .displayName = "Flutter Rate",
            .defaultValue = 7.5f,
            .minValue = 2.0f,
            .maxValue = 28.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponential,
            .midiCC = *MidiCCs::kOscParam0 + 3,
            .valueFormatter = createFrequencyFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.flutterRateHz = *val; });

        helper.addParam(
          *OxideParamId::kTapeBiasSlew,
          {
            .displayName = "Tape Bias (Slew)",
            .defaultValue = 0.30f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kOscParam0 + 4,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.tapeBiasSlew = *val; });

        helper.addParam(
          *OxideParamId::kPreampGain,
          {
            .displayName = "Preamp Gain",
            .defaultValue = 6.0f,
            .minValue = 0.0f,
            .maxValue = 24.0f,
            .midiCC = *MidiCCs::kOscParam0 + 5,
            .valueFormatter =
              [](const Patch& /*patch*/, Patch::paramvalue_t value)
            { return fmt::format("+{:.1f} dB", value); },
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.preampGainDb = *val; });

        // =====================================================================
        // Page 2: Sallen-Key Filter (6 knobs)
        // =====================================================================
        helper.addParam(
          *OxideParamId::kFilterCutoff,
          {
            .displayName = "Cutoff",
            .defaultValue = 2400.0f,
            .minValue = 40.0f,
            .maxValue = 16000.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponentialSteep,
            .midiCC = *MidiCCs::kFilterCutoff,
            .valueFormatter = createFrequencyFormatter(16000.0f),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.filterCutoffHz = *val; });

        helper.addParam(
          *OxideParamId::kFilterResonance,
          {
            .displayName = "Resonance",
            .defaultValue = 0.35f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kFilterResonance,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.filterResonance = *val; });

        helper.addParam(
          *OxideParamId::kRailSag,
          {
            .displayName = "Rail Sag",
            .defaultValue = 0.25f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kOscParam0 + 6,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.railSag = *val; });

        helper.addParam(
          *OxideParamId::kFilterEnvAmount,
          {
            .displayName = "Filter Env Amt",
            .defaultValue = 0.40f,
            .minValue = -1.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kFilterEnvAmount,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.filterEnvAmount = *val; });

        helper.addParam(
          *OxideParamId::kLpBpMorph,
          {
            .displayName = "LP / BP Morph",
            .defaultValue = 0.0f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kFilterType,
            .valueFormatter =
              [](const Patch& /*patch*/, Patch::paramvalue_t value)
            {
                if (value <= 0.02f) return std::string("LP");
                if (value >= 0.98f) return std::string("BP");
                return fmt::format("{:.0f}% BP", value * 100.0f);
            },
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.lpBpMorph = *val; });

        helper.addParam(
          *OxideParamId::kDustCrush,
          {
            .displayName = "Dust / Crush",
            .defaultValue = 0.25f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kOscParam0 + 7,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.dustCrush = *val; });

        // =====================================================================
        // Page 3: Envelopes & Drift (6 knobs)
        // =====================================================================
        helper.addParam(
          *OxideParamId::kPadAttack,
          {
            .displayName = "Pad Attack",
            .defaultValue = 0.45f,
            .minValue = 0.005f,
            .maxValue = 6.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponential,
            .midiCC = *MidiCCs::kAmpEnvAttack,
            .valueFormatter = createTimeFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.padAttackSec = *val; });

        helper.addParam(
          *OxideParamId::kPadRelease,
          {
            .displayName = "Pad Release",
            .defaultValue = 1.80f,
            .minValue = 0.02f,
            .maxValue = 8.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponential,
            .midiCC = *MidiCCs::kAmpEnvRelease,
            .valueFormatter = createTimeFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.padReleaseSec = *val; });

        helper.addParam(
          *OxideParamId::kFilterAttack,
          {
            .displayName = "Filter Attack",
            .defaultValue = 0.35f,
            .minValue = 0.005f,
            .maxValue = 5.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponential,
            .midiCC = *MidiCCs::kFilterEnvAttack,
            .valueFormatter = createTimeFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.filterAttackSec = *val; });

        helper.addParam(
          *OxideParamId::kFilterDecay,
          {
            .displayName = "Filter Decay",
            .defaultValue = 1.40f,
            .minValue = 0.02f,
            .maxValue = 6.0f,
            .editCurve = Patch::Metadata::Param::Curve::kExponential,
            .midiCC = *MidiCCs::kFilterEnvDecay,
            .valueFormatter = createTimeFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.filterDecaySec = *val; });

        helper.addParam(
          *OxideParamId::kDriftLfo,
          {
            .displayName = "Drift LFO",
            .defaultValue = 0.30f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kLfo1Frequency,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.driftLfo = *val; });

        helper.addParam(
          *OxideParamId::kVelToDrive,
          {
            .displayName = "Vel -> Drive",
            .defaultValue = 0.45f,
            .minValue = 0.0f,
            .maxValue = 1.0f,
            .midiCC = *MidiCCs::kVelocityVolume,
            .valueFormatter = createPercentFormatter(),
          },
          [](auto& voice, Patch::optional_paramvalue_t val) { voice.velToDrive = *val; });

        // =====================================================================
        // Editor Layouts (Tracker flat 6-knob pages + Polyend Synth 3x3 grid)
        // =====================================================================
        metadata.layoutFlat = Patch::Metadata::EditorLayout{
            .sections = {
              {
                .name = "Tape Oscillator",
                .shortName = "Tape",
                .elements = {
                  { .type = EditorElement::Type::kSampleSlot, .id = 0 },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kSampleTune },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kStartOffset },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kWowDepth },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFlutterRate },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kTapeBiasSlew },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPreampGain },
                },
              },
              {
                .name = "Sallen-Key Filter",
                .shortName = "Filter",
                .elements = {
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterCutoff },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterResonance },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kRailSag },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterEnvAmount },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kLpBpMorph },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kDustCrush },
                },
              },
              {
                .name = "Envelopes & Drift",
                .shortName = "Env",
                .elements = {
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPadAttack },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPadRelease },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterAttack },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterDecay },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kDriftLfo },
                  { .type = EditorElement::Type::kParam, .id = *OxideParamId::kVelToDrive },
                },
              },
            },
        };

        metadata.layout33 = Patch::Metadata::EditorLayout{
            .sections = {
              {
                .name = "Tape Oscillator",
                .shortName = "Tape",
                .subsections = {
                  {
                    .name = "Transport",
                    .elements = {
                      { .type = EditorElement::Type::kSampleSlot, .id = 0 },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kSampleTune },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kStartOffset },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kWowDepth },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFlutterRate },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kTapeBiasSlew },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPreampGain },
                    },
                  },
                },
              },
              {
                .name = "Sallen-Key Filter",
                .shortName = "Filter",
                .subsections = {
                  {
                    .name = "Sallen-Key",
                    .elements = {
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterCutoff },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterResonance },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kRailSag },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterEnvAmount },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kLpBpMorph },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kDustCrush },
                    },
                  },
                },
              },
              {
                .name = "Envelopes & Drift",
                .shortName = "Env",
                .subsections = {
                  {
                    .name = "Envelopes",
                    .elements = {
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPadAttack },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kPadRelease },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterAttack },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kFilterDecay },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kDriftLfo },
                      { .type = EditorElement::Type::kParam, .id = *OxideParamId::kVelToDrive },
                    },
                  },
                },
              },
            },
        };

        metadata.layout23 = metadata.layoutFlat;

        // =====================================================================
        // Default Performance Macros (6 user macros)
        // =====================================================================
        metadata.initDefaultMacros = [](auto& macros)
        {
            macros[0] = Patch::Metadata::Macro{
                .displayName = "Tape Decay",
                .modifiers = {
                  { *OxideParamId::kWowDepth, 0.55f },
                  { *OxideParamId::kTapeBiasSlew, 0.50f },
                  { *OxideParamId::kDustCrush, 0.45f },
                },
                .bipolar = false,
            };
            macros[1] = Patch::Metadata::Macro{
                .displayName = "Filter Howl",
                .modifiers = {
                  { *OxideParamId::kFilterCutoff, 0.75f },
                  { *OxideParamId::kFilterResonance, 0.45f },
                },
                .bipolar = true,
            };
            macros[2] = Patch::Metadata::Macro{
                .displayName = "Starve Rail",
                .modifiers = {
                  { *OxideParamId::kPreampGain, 0.65f },
                  { *OxideParamId::kRailSag, 0.70f },
                },
                .bipolar = false,
            };
            macros[3] = Patch::Metadata::Macro{
                .displayName = "LP -> BP Morph",
                .modifiers = {
                  { *OxideParamId::kLpBpMorph, 1.0f },
                },
                .bipolar = false,
            };
            macros[4] = Patch::Metadata::Macro{
                .displayName = "Pad Bloom",
                .modifiers = {
                  { *OxideParamId::kPadAttack, 0.65f },
                  { *OxideParamId::kPadRelease, 0.65f },
                },
                .bipolar = true,
            };
            macros[5] = Patch::Metadata::Macro{
                .displayName = "Drift & Dust",
                .modifiers = {
                  { *OxideParamId::kDriftLfo, 0.65f },
                  { *OxideParamId::kDustCrush, 0.55f },
                },
                .bipolar = false,
            };
        };

        metadata.outputChannels = Patch::Metadata::OutputChannels::kStereo;
    }

  private:
    enum class PadEnvStage : uint8_t
    {
        kIdle = 0,
        kAttack,
        kSustain,
        kRelease,
    };

    enum class FilterEnvStage : uint8_t
    {
        kIdle = 0,
        kAttack,
        kDecay,
        kRelease,
    };

    /// Safely fetch SampleSlot 0 if loaded and ready.
    const Sample* getActiveSample() const
    {
        const Patch* p = getPatch();
        if (p == nullptr)
        {
            return nullptr;
        }
        const Sample* s = p->getSample(0);
        if (s == nullptr || !s->ready || s->data.empty() || s->format.channels < 1)
        {
            return nullptr;
        }
        return s;
    }

    /// Fast xorshift32 bipolar white noise in [-1.0f, +1.0f] for subtle tape dust.
    float nextNoiseFloat()
    {
        uint32_t x = noiseState;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        noiseState = x;
        return static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
    }

    int voiceIndex = 0;

    // Page 1: Tape / Sample parameters
    float sampleTuneSemitones = 0.0f;
    float startOffset = 0.0f;
    float wowDepth = 0.22f;
    float flutterRateHz = 7.5f;
    float tapeBiasSlew = 0.30f;
    float preampGainDb = 6.0f;

    // Page 2: Sallen-Key Filter parameters
    float filterCutoffHz = 2400.0f;
    float filterResonance = 0.35f;
    float railSag = 0.25f;
    float filterEnvAmount = 0.40f;
    float lpBpMorph = 0.0f;
    float dustCrush = 0.25f;

    // Page 3: Envelopes & Drift parameters
    float padAttackSec = 0.45f;
    float padReleaseSec = 1.80f;
    float filterAttackSec = 0.35f;
    float filterDecaySec = 1.40f;
    float driftLfo = 0.30f;
    float velToDrive = 0.45f;

    // Voice note & envelope state
    float activeNote = 60.0f;
    float noteVelocity = 1.0f;
    PadEnvStage padEnvStage = PadEnvStage::kIdle;
    float padEnv = 0.0f;
    FilterEnvStage filterEnvStage = FilterEnvStage::kIdle;
    float filterEnv = 0.0f;

    // Sample transport & fallback oscillator state (split int+float for VFPv5-sp-d16)
    uint32_t sampleFrameIdx = 0u;
    float sampleFrac = 0.0f;
    float fallbackPhaseA = 0.0f;
    float fallbackPhaseB = 0.0f;
    float fallbackSubPhase = 0.0f;

    // Tape Wow / Flutter / Drift LFO phases
    float wowPhaseA = 0.0f;
    float wowPhaseB = 0.0f;
    float flutterPhase = 0.0f;
    float driftPhase = 0.0f;

    // Nonlinear tape & filter states
    float slewState = 0.0f;
    float dcPrevIn = 0.0f;
    float dcPrevOut = 0.0f;
    float sagEnv = 0.0f;
    float skS1 = 0.0f;
    float skS2 = 0.0f;

    // Dust / Crush tail degradation state
    int crushHoldCounter = 0;
    float crushHeldSample = 0.0f;
    uint32_t noiseState = 0x51A7C3E1u;

    std::array<float, kAudioBufferSize> lastGraphSamples{};
};

} // namespace polysynth

PSYN_REGISTER_CPP_VOICE(polysynth::OxideSynthVoice)
