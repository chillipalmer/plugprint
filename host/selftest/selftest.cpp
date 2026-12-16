// Self-test plugin for the plugin host.
//
// One bundle with three effects:
//   "Selftest B04"   the B04 peaking biquad (1 kHz, +9 dB, Q 2)
//   "Selftest B06"   the B06 soft clip inside the same 16x oversampler, 48 or 96 kHz
//   "Selftest Fault" a pass-through whose "Fault" parameter makes it crash,
//                    hang or output NaN, so the host's failure handling can be tested;
//                    in real-time process mode it also lowers its output by 10%, so
//                    the lab's offline versus real-time check has a target that fails it
//
// Every effect has a "Trim" parameter (-12 to +12 dB, default 0 dB) that is
// saved in the component state, so parameter and state round trips can be
// checked. Mono and stereo buses are both accepted (input and output must
// match); each channel is processed independently with its own state.
//
// The DSP mirrors benchmarks/processors exactly, in double precision, so the
// hosted plugin must match the Python benchmark backend to float32 rounding.

#include "b06_fir.h"

#include "base/source/fstreamer.h"
#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/vsttypes.h"
#include "public.sdk/source/main/pluginfactory.h"
#include "public.sdk/source/vst/vstaudioeffect.h"
#include "public.sdk/source/vst/vsteditcontroller.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

namespace Steinberg {
namespace Vst {
namespace Selftest {

enum Kind : int { kB04 = 0, kB06 = 1, kFault = 2 };
enum ParamIds : ParamID { kTrimId = 0, kFaultId = 1 };

static const FUID kControllerUID (0x5A1E0001, 0x6C1A4B10, 0x9E3C11D2, 0x7F00A001);
static const FUID kProcessorUIDs[3] = {
    FUID (0x5A1E0002, 0x6C1A4B10, 0x9E3C11D2, 0x7F00A002),
    FUID (0x5A1E0003, 0x6C1A4B10, 0x9E3C11D2, 0x7F00A003),
    FUID (0x5A1E0004, 0x6C1A4B10, 0x9E3C11D2, 0x7F00A004),
};

constexpr double kPi = 3.14159265358979323846;

static double trimGain (ParamValue norm) { return std::pow (10.0, (-12.0 + 24.0 * norm) / 20.0); }

//------------------------------------------------------------------------
// B04: peaking biquad, transposed direct form II (as scipy's lfilter).
struct Biquad
{
	double b0 {1}, b1 {0}, b2 {0}, a1 {0}, a2 {0};
	double z1 {0}, z2 {0};

	void design (double f0, double gainDb, double q, double fs)
	{
		const double A = std::pow (10.0, gainDb / 40.0);
		const double w0 = 2.0 * kPi * f0 / fs;
		const double alpha = std::sin (w0) / (2.0 * q);
		const double c = std::cos (w0);
		const double a0 = 1.0 + alpha / A;
		b0 = (1.0 + alpha * A) / a0;
		b1 = (-2.0 * c) / a0;
		b2 = (1.0 - alpha * A) / a0;
		a1 = (-2.0 * c) / a0;
		a2 = (1.0 - alpha / A) / a0;
		z1 = z2 = 0.0;
	}

	double tick (double x)
	{
		const double y = b0 * x + z1;
		z1 = b1 * x + z2 - a1 * y;
		z2 = b2 * x - a2 * y;
		return y;
	}
};

//------------------------------------------------------------------------
// B06: tanh(4v)/tanh(4) at 16x. Upsampling is the zero-stuffed input filtered
// by factor * h; downsampling filters by h and keeps every factor-th sample.
// Total delay (taps - 1) / factor = 56 base-rate samples.
struct SoftClip16x
{
	static constexpr int kHist = (kB06Taps + kB06Factor - 1) / kB06Factor;
	const double* h = kB06Fir48000;
	std::array<double, kHist> x {};        // base-rate input history, x[0] newest
	std::vector<double> v = std::vector<double> (1024, 0.0);  // oversampled curve output ring
	int vpos {0};
	const double norm = std::tanh (4.0);

	void reset (double fs)
	{
		h = fs == 96000.0 ? kB06Fir96000 : kB06Fir48000;
		x.fill (0.0);
		std::fill (v.begin (), v.end (), 0.0);
		vpos = 0;
	}

	double tick (double in)
	{
		for (int k = kHist - 1; k > 0; --k)
			x[k] = x[k - 1];
		x[0] = in;
		for (int p = 0; p < kB06Factor; ++p)
		{
			double u = 0.0;
			for (int k = 0; k < kHist; ++k)
			{
				const int i = p + k * kB06Factor;
				if (i < kB06Taps)
					u += h[i] * kB06Factor * x[k];
			}
			vpos = (vpos + 1) & 1023;
			v[vpos] = std::tanh (4.0 * u) / norm;
		}
		// The newest oversampled sample is phase factor-1 of this base sample;
		// phase 0 sits factor-1 positions back.
		const int base = (vpos - (kB06Factor - 1)) & 1023;
		double y = 0.0;
		for (int i = 0; i < kB06Taps; ++i)
			y += h[i] * v[(base - i) & 1023];
		return y;
	}
};

//------------------------------------------------------------------------
class Processor : public AudioEffect
{
public:
	explicit Processor (Kind k) : kind (k) { setControllerClass (kControllerUID); }

	tresult PLUGIN_API initialize (FUnknown* context) SMTG_OVERRIDE
	{
		tresult r = AudioEffect::initialize (context);
		if (r != kResultTrue)
			return r;
		addAudioInput (STR16 ("Input"), SpeakerArr::kStereo);
		addAudioOutput (STR16 ("Output"), SpeakerArr::kStereo);
		return kResultTrue;
	}

	tresult PLUGIN_API setBusArrangements (SpeakerArrangement* inputs, int32 numIns,
	                                       SpeakerArrangement* outputs, int32 numOuts) SMTG_OVERRIDE
	{
		if (numIns != 1 || numOuts != 1 || inputs[0] != outputs[0])
			return kResultFalse;
		if (inputs[0] != SpeakerArr::kMono && inputs[0] != SpeakerArr::kStereo)
			return kResultFalse;
		return AudioEffect::setBusArrangements (inputs, numIns, outputs, numOuts);
	}

	tresult PLUGIN_API canProcessSampleSize (int32 size) SMTG_OVERRIDE
	{
		return size == kSample32 ? kResultTrue : kResultFalse;
	}

	tresult PLUGIN_API setupProcessing (ProcessSetup& setup) SMTG_OVERRIDE
	{
		if (kind == kB06 && setup.sampleRate != 48000.0 && setup.sampleRate != 96000.0)
			return kResultFalse;
		return AudioEffect::setupProcessing (setup);
	}

	uint32 PLUGIN_API getLatencySamples () SMTG_OVERRIDE
	{
		return kind == kB06 ? (kB06Taps - 1) / kB06Factor : 0;
	}

	tresult PLUGIN_API setActive (TBool state) SMTG_OVERRIDE
	{
		if (state)
		{
			for (auto& b : biquads)
				b.design (1000.0, 9.0, 2.0, processSetup.sampleRate);
			for (auto& c : clips)
				c.reset (processSetup.sampleRate);
		}
		return AudioEffect::setActive (state);
	}

	tresult PLUGIN_API process (ProcessData& data) SMTG_OVERRIDE
	{
		if (data.inputParameterChanges)
		{
			const int32 n = data.inputParameterChanges->getParameterCount ();
			for (int32 i = 0; i < n; ++i)
			{
				IParamValueQueue* q = data.inputParameterChanges->getParameterData (i);
				if (!q || q->getPointCount () <= 0)
					continue;
				int32 offset;
				ParamValue value;
				if (q->getPoint (q->getPointCount () - 1, offset, value) != kResultTrue)
					continue;
				if (q->getParameterId () == kTrimId)
					trim = value;
				else if (q->getParameterId () == kFaultId)
					fault = value;
			}
		}
		if (data.numSamples <= 0 || data.numInputs < 1 || data.numOutputs < 1)
			return kResultOk;
		if (kind == kFault)
			applyFault ();

		double g = trimGain (trim);
		if (kind == kFault && data.processMode == kRealtime)
			g *= 0.9;
		const int32 channels = data.outputs[0].numChannels;
		for (int32 ch = 0; ch < channels && ch < 2; ++ch)
		{
			const float* in = data.inputs[0].channelBuffers32[ch];
			float* out = data.outputs[0].channelBuffers32[ch];
			for (int32 s = 0; s < data.numSamples; ++s)
			{
				const double x = in[s];
				double y = x;
				if (kind == kB04)
					y = biquads[ch].tick (x);
				else if (kind == kB06)
					y = clips[ch].tick (x);
				else if (fault >= 0.75)
					y = std::numeric_limits<double>::quiet_NaN ();
				out[s] = static_cast<float> (g == 1.0 ? y : g * y);
			}
		}
		data.outputs[0].silenceFlags = 0;
		return kResultOk;
	}

	tresult PLUGIN_API setState (IBStream* state) SMTG_OVERRIDE
	{
		IBStreamer s (state, kLittleEndian);
		double t, f;
		if (!s.readDouble (t) || !s.readDouble (f))
			return kResultFalse;
		trim = t;
		fault = f;
		return kResultOk;
	}

	tresult PLUGIN_API getState (IBStream* state) SMTG_OVERRIDE
	{
		IBStreamer s (state, kLittleEndian);
		s.writeDouble (trim);
		s.writeDouble (fault);
		return kResultOk;
	}

	static FUnknown* createB04 (void*) { return (IAudioProcessor*)new Processor (kB04); }
	static FUnknown* createB06 (void*) { return (IAudioProcessor*)new Processor (kB06); }
	static FUnknown* createFault (void*) { return (IAudioProcessor*)new Processor (kFault); }

private:
	void applyFault ()
	{
		if (fault >= 0.25 && fault < 0.5)
			std::abort ();
		if (fault >= 0.5 && fault < 0.75)
			for (;;)
				std::this_thread::sleep_for (std::chrono::seconds (1));
	}

	Kind kind;
	ParamValue trim {0.5};
	ParamValue fault {0.0};
	std::array<Biquad, 2> biquads;
	std::array<SoftClip16x, 2> clips;
};

//------------------------------------------------------------------------
class Controller : public EditController
{
public:
	tresult PLUGIN_API initialize (FUnknown* context) SMTG_OVERRIDE
	{
		tresult r = EditController::initialize (context);
		if (r != kResultTrue)
			return r;
		parameters.addParameter (STR16 ("Trim"), STR16 ("dB"), 0, 0.5, ParameterInfo::kCanAutomate,
		                         kTrimId);
		parameters.addParameter (STR16 ("Fault"), nullptr, 3, 0.0, ParameterInfo::kIsList, kFaultId);
		return kResultTrue;
	}

	tresult PLUGIN_API setComponentState (IBStream* state) SMTG_OVERRIDE
	{
		IBStreamer s (state, kLittleEndian);
		double t, f;
		if (!s.readDouble (t) || !s.readDouble (f))
			return kResultFalse;
		setParamNormalized (kTrimId, t);
		setParamNormalized (kFaultId, f);
		return kResultOk;
	}

	static FUnknown* create (void*) { return (IEditController*)new Controller; }
};

} // namespace Selftest
} // namespace Vst
} // namespace Steinberg

using namespace Steinberg;
using namespace Steinberg::Vst;
using namespace Steinberg::Vst::Selftest;

#define SELFTEST_VERSION "1.0.0"

BEGIN_FACTORY_DEF ("plugprint", "", "")

DEF_CLASS2 (INLINE_UID_FROM_FUID (kProcessorUIDs[kB04]), PClassInfo::kManyInstances,
            kVstAudioEffectClass, "Selftest B04", Vst::kDistributable, PlugType::kFxEQ,
            SELFTEST_VERSION, kVstVersionString, Processor::createB04)
DEF_CLASS2 (INLINE_UID_FROM_FUID (kProcessorUIDs[kB06]), PClassInfo::kManyInstances,
            kVstAudioEffectClass, "Selftest B06", Vst::kDistributable, PlugType::kFxDistortion,
            SELFTEST_VERSION, kVstVersionString, Processor::createB06)
DEF_CLASS2 (INLINE_UID_FROM_FUID (kProcessorUIDs[kFault]), PClassInfo::kManyInstances,
            kVstAudioEffectClass, "Selftest Fault", Vst::kDistributable, PlugType::kFx,
            SELFTEST_VERSION, kVstVersionString, Processor::createFault)
DEF_CLASS2 (INLINE_UID_FROM_FUID (kControllerUID), PClassInfo::kManyInstances,
            kVstComponentControllerClass, "Selftest Controller", 0, "", SELFTEST_VERSION,
            kVstVersionString, Controller::create)

END_FACTORY
