// plugprint-host: an isolated worker that hosts one effect plugin instance.
//
// The lab starts one worker process per plugin instance and talks to it over
// stdin and stdout. A crash or hang in the plugin takes down only this
// process; the lab sees end of stream or a timeout.
//
// Protocol (version 1). Each request is one line of flat JSON (string,
// number and boolean values only). Each reply is one line of JSON. A
// "process" request is followed by n little-endian float32 samples, and its
// reply (when ok) by n float32 samples.
//
//   {"cmd":"hello"}                                       -> {"ok":true,"protocol":1}
//   {"cmd":"load","path":P}                               -> {"ok":true,"classes":[...]}
//   {"cmd":"open","class":I,"sample_rate":SR,"max_block":N,"channels":"auto|mono|stereo",
//    "mode":"offline|realtime"}
//                                                         -> {"ok":true,"latency":L,"tail":T,"channels":C}
//   {"cmd":"params"}  -> {"ok":true,"params":[{id,title,units,steps,default,flags,value,display}]}
//   {"cmd":"value_of","id":ID,"text":"..."}               -> {"ok":true,"value":V}
//   {"cmd":"set_param","id":ID,"value":V}                 -> {"ok":true}
//   {"cmd":"process","n":N} + N floats                    -> {"ok":true,"n":N,"lr_max_diff":D} + N floats
//   {"cmd":"get_state"}                                   -> {"ok":true,"component":B64,"controller":B64}
//   {"cmd":"set_state","component":B64,"controller":B64}  -> {"ok":true}
//   {"cmd":"latency"}                                     -> {"ok":true,"latency":L}
//   {"cmd":"reset"}                                       -> {"ok":true}
//   {"cmd":"quit"}                                        -> {"ok":true}, then exit
//
// Errors reply {"ok":false,"error":"..."}. The plugin's own console output is
// sent to stderr so it can never corrupt the protocol stream.

#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/vsttypes.h"
#include "public.sdk/source/common/memorystream.h"
#include "public.sdk/source/vst/hosting/hostclasses.h"
#include "public.sdk/source/vst/hosting/module.h"
#include "public.sdk/source/vst/hosting/parameterchanges.h"
#include "public.sdk/source/vst/hosting/plugprovider.h"
#include "public.sdk/source/vst/hosting/processdata.h"
#include "public.sdk/source/vst/utility/stringconvert.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace {

constexpr int kProtocol = 1;
FILE* gOut = nullptr;  // the protocol stream (the original stdout)

//------------------------------------------------------------------------ JSON

struct Value
{
	enum Type { kNone, kString, kNumber, kBool } type {kNone};
	std::string s;
	double n {0};
	bool b {false};
};
using Request = std::map<std::string, Value>;

bool parseString (const std::string& t, size_t& i, std::string& out)
{
	if (t[i] != '"')
		return false;
	++i;
	while (i < t.size () && t[i] != '"')
	{
		char c = t[i++];
		if (c == '\\' && i < t.size ())
		{
			char e = t[i++];
			switch (e)
			{
				case 'n': out += '\n'; break;
				case 't': out += '\t'; break;
				case 'r': out += '\r'; break;
				case 'b': out += '\b'; break;
				case 'f': out += '\f'; break;
				case 'u':
				{
					if (i + 4 > t.size ())
						return false;
					unsigned code = std::stoul (t.substr (i, 4), nullptr, 16);
					i += 4;
					if (code < 0x80)
						out += static_cast<char> (code);
					else if (code < 0x800)
					{
						out += static_cast<char> (0xC0 | (code >> 6));
						out += static_cast<char> (0x80 | (code & 0x3F));
					}
					else
					{
						out += static_cast<char> (0xE0 | (code >> 12));
						out += static_cast<char> (0x80 | ((code >> 6) & 0x3F));
						out += static_cast<char> (0x80 | (code & 0x3F));
					}
					break;
				}
				default: out += e;
			}
		}
		else
			out += c;
	}
	if (i >= t.size ())
		return false;
	++i;
	return true;
}

void skipWs (const std::string& t, size_t& i)
{
	while (i < t.size () && std::isspace (static_cast<unsigned char> (t[i])))
		++i;
}

bool parseRequest (const std::string& t, Request& req)
{
	size_t i = 0;
	skipWs (t, i);
	if (i >= t.size () || t[i++] != '{')
		return false;
	skipWs (t, i);
	if (i < t.size () && t[i] == '}')
		return true;
	while (i < t.size ())
	{
		skipWs (t, i);
		std::string key;
		if (!parseString (t, i, key))
			return false;
		skipWs (t, i);
		if (i >= t.size () || t[i++] != ':')
			return false;
		skipWs (t, i);
		Value v;
		if (i < t.size () && t[i] == '"')
		{
			v.type = Value::kString;
			if (!parseString (t, i, v.s))
				return false;
		}
		else if (t.compare (i, 4, "true") == 0)
		{
			v.type = Value::kBool;
			v.b = true;
			i += 4;
		}
		else if (t.compare (i, 5, "false") == 0)
		{
			v.type = Value::kBool;
			i += 5;
		}
		else
		{
			char* end = nullptr;
			v.n = std::strtod (t.c_str () + i, &end);
			if (end == t.c_str () + i)
				return false;
			v.type = Value::kNumber;
			i = static_cast<size_t> (end - t.c_str ());
		}
		req[key] = v;
		skipWs (t, i);
		if (i < t.size () && t[i] == ',')
		{
			++i;
			continue;
		}
		if (i < t.size () && t[i] == '}')
			return true;
		return false;
	}
	return false;
}

std::string quote (const std::string& s)
{
	std::string o = "\"";
	for (unsigned char c : s)
	{
		if (c == '"' || c == '\\')
		{
			o += '\\';
			o += static_cast<char> (c);
		}
		else if (c < 0x20)
		{
			char buf[8];
			std::snprintf (buf, sizeof buf, "\\u%04x", c);
			o += buf;
		}
		else
			o += static_cast<char> (c);
	}
	return o + "\"";
}

std::string num (double v)
{
	if (!std::isfinite (v))
		return "null";
	char buf[32];
	std::snprintf (buf, sizeof buf, "%.17g", v);
	return buf;
}

//------------------------------------------------------------------------ base64

const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64encode (const char* data, size_t n)
{
	std::string o;
	for (size_t i = 0; i < n; i += 3)
	{
		uint32_t v = static_cast<uint8_t> (data[i]) << 16;
		if (i + 1 < n)
			v |= static_cast<uint8_t> (data[i + 1]) << 8;
		if (i + 2 < n)
			v |= static_cast<uint8_t> (data[i + 2]);
		o += kB64[(v >> 18) & 63];
		o += kB64[(v >> 12) & 63];
		o += i + 1 < n ? kB64[(v >> 6) & 63] : '=';
		o += i + 2 < n ? kB64[v & 63] : '=';
	}
	return o;
}

bool b64decode (const std::string& s, std::vector<char>& out)
{
	int val = 0, bits = -8;
	for (char c : s)
	{
		if (c == '=')
			break;
		const char* p = std::strchr (kB64, c);
		if (!p || c == 0)
			return false;
		val = (val << 6) + static_cast<int> (p - kB64);
		bits += 6;
		if (bits >= 0)
		{
			out.push_back (static_cast<char> ((val >> bits) & 0xFF));
			bits -= 8;
		}
	}
	return true;
}

//------------------------------------------------------------------------ io

void reply (const std::string& json)
{
	std::fputs (json.c_str (), gOut);
	std::fputc ('\n', gOut);
	std::fflush (gOut);
}

void fail (const std::string& msg) { reply ("{\"ok\":false,\"error\":" + quote (msg) + "}"); }

bool readExact (void* dst, size_t n)
{
	char* p = static_cast<char*> (dst);
	while (n > 0)
	{
		size_t got = std::fread (p, 1, n, stdin);
		if (got == 0)
			return false;
		p += got;
		n -= got;
	}
	return true;
}

//------------------------------------------------------------------------ host

class Host
{
public:
	~Host () { close (); }

	void load (const std::string& path)
	{
		close ();
		module.reset ();
		classes.clear ();
		std::string err;
		module = VST3::Hosting::Module::create (path, err);
		if (!module)
			return fail ("could not load the bundle: " + err);
		std::ostringstream o;
		o << "{\"ok\":true,\"classes\":[";
		int index = 0;
		for (auto& ci : module->getFactory ().classInfos ())
		{
			if (ci.category () != kVstAudioEffectClass)
				continue;
			classes.push_back (ci);
			if (index)
				o << ",";
			o << "{\"index\":" << index++ << ",\"name\":" << quote (ci.name ())
			  << ",\"vendor\":" << quote (ci.vendor ()) << ",\"version\":" << quote (ci.version ())
			  << ",\"sub_categories\":" << quote (ci.subCategoriesString ())
			  << ",\"cid\":" << quote (ci.ID ().toString ()) << "}";
		}
		o << "]}";
		reply (o.str ());
	}

	void open (Request& r)
	{
		if (!module)
			return fail ("no bundle loaded");
		const int index = static_cast<int> (r["class"].n);
		if (index < 0 || index >= static_cast<int> (classes.size ()))
			return fail ("no such effect class");
		close ();
		sampleRate = r.count ("sample_rate") ? r["sample_rate"].n : 48000.0;
		maxBlock = r.count ("max_block") ? static_cast<int32> (r["max_block"].n) : 4096;
		const std::string want = r.count ("channels") ? r["channels"].s : "auto";
		const std::string modeName = r.count ("mode") ? r["mode"].s : "offline";
		if (modeName != "offline" && modeName != "realtime")
			return fail ("mode is offline or realtime");
		const int32 mode = modeName == "realtime" ? kRealtime : kOffline;

		provider = owned (new PlugProvider (module->getFactory (), classes[index], true));
		if (!provider->initialize ())
		{
			provider = nullptr;
			return fail ("the plugin failed to initialise");
		}
		component = provider->getComponentPtr ();
		controller = provider->getControllerPtr ();
		processor = FUnknownPtr<IAudioProcessor> (component);
		if (!processor)
			return fail ("the component has no audio processor");
		if (processor->canProcessSampleSize (kSample32) != kResultTrue)
			return fail ("the plugin cannot process 32-bit samples");

		if (!setupBuses (want))
			return fail ("the plugin accepts neither a mono nor a stereo main bus pair");

		ProcessSetup setup {mode, kSample32, maxBlock, sampleRate};
		if (processor->setupProcessing (setup) != kResultOk)
			return fail ("the plugin refused the process setup (sample rate or block size)");
		if (!data.prepare (*component, maxBlock, kSample32))
			return fail ("could not prepare process buffers");
		if (data.numInputs < 1 || data.numOutputs < 1 || data.inputs[0].numChannels != channels ||
		    data.outputs[0].numChannels != channels)
			return fail ("process buffers do not match the bus arrangement");
		if (component->setActive (true) != kResultOk)
			return fail ("the plugin refused activation");
		processor->setProcessing (true);
		active = true;

		std::memset (&context, 0, sizeof context);
		context.sampleRate = sampleRate;
		context.tempo = 120.0;
		context.timeSigNumerator = 4;
		context.timeSigDenominator = 4;
		context.state = ProcessContext::kPlaying | ProcessContext::kTempoValid |
		                ProcessContext::kTimeSigValid | ProcessContext::kContTimeValid;
		data.processContext = &context;
		data.inputParameterChanges = &paramChanges;
		data.processMode = mode;

		reply ("{\"ok\":true,\"latency\":" + num (processor->getLatencySamples ()) +
		       ",\"tail\":" + num (processor->getTailSamples ()) +
		       ",\"channels\":" + num (channels) + ",\"max_block\":" + num (maxBlock) + ",\"mode\":\"" + modeName + "\"}");
	}

	void params ()
	{
		if (!controller)
			return fail ("no editor controller");
		std::ostringstream o;
		o << "{\"ok\":true,\"params\":[";
		const int32 n = controller->getParameterCount ();
		for (int32 i = 0; i < n; ++i)
		{
			ParameterInfo info {};
			if (controller->getParameterInfo (i, info) != kResultOk)
				continue;
			if (i)
				o << ",";
			o << "{\"id\":" << info.id << ",\"title\":" << quote (VST3::StringConvert::convert (info.title))
			  << ",\"units\":" << quote (VST3::StringConvert::convert (info.units))
			  << ",\"steps\":" << info.stepCount << ",\"default\":" << num (info.defaultNormalizedValue);
			const ParamValue value = controller->getParamNormalized (info.id);
			String128 text {};
			const bool shown = controller->getParamStringByValue (info.id, value, text) == kResultOk;
			o << ",\"flags\":" << info.flags << ",\"value\":" << num (value)
			  << ",\"display\":" << (shown ? quote (VST3::StringConvert::convert (text)) : std::string ("null"))
			  << "}";
		}
		o << "]}";
		reply (o.str ());
	}

	void valueOf (Request& r)
	{
		if (!controller)
			return fail ("no editor controller");
		const ParamID id = static_cast<ParamID> (r["id"].n);
		String128 text {};
		VST3::StringConvert::convert (r["text"].s, text);
		ParamValue v = 0.0;
		if (controller->getParamValueByString (id, text, v) != kResultOk)
			return fail ("the plugin cannot read that value");
		reply ("{\"ok\":true,\"value\":" + num (v) + "}");
	}

	void setParam (Request& r)
	{
		if (!active)
			return fail ("no open instance");
		const ParamID id = static_cast<ParamID> (r["id"].n);
		const double v = r["value"].n;
		if (!(v >= 0.0 && v <= 1.0))
			return fail ("normalised value must be in [0, 1]");
		if (controller)
			controller->setParamNormalized (id, v);
		int32 index = 0;
		if (auto* q = paramChanges.addParameterData (id, index))
		{
			int32 pi = 0;
			q->addPoint (0, v, pi);
		}
		// Hand the change to the processor now (a zero-sample process call is
		// the standard flush), so a state saved next already holds it.
		data.numSamples = 0;
		processor->process (data);
		paramChanges.clearQueue ();
		reply ("{\"ok\":true}");
	}

	void process (Request& r)
	{
		const long n = static_cast<long> (r["n"].n);
		if (n < 0)
			return fail ("negative sample count");
		std::vector<float> in (static_cast<size_t> (n));
		if (n && !readExact (in.data (), sizeof (float) * static_cast<size_t> (n)))
			std::exit (2);  // the lab went away mid-request
		if (!active)
			return fail ("no open instance");
		if (n > maxBlock)
			return fail ("block of " + std::to_string (n) + " samples exceeds max_block " +
			             std::to_string (maxBlock));
		for (int c = 0; c < channels; ++c)
		{
			std::memcpy (data.inputs[0].channelBuffers32[c], in.data (), sizeof (float) * n);
			std::fill (data.outputs[0].channelBuffers32[c], data.outputs[0].channelBuffers32[c] + n, 0.f);
		}
		const float* out0 = data.outputs[0].channelBuffers32[0];
		const float* out1 = channels == 2 ? data.outputs[0].channelBuffers32[1] : nullptr;
		data.numSamples = static_cast<int32> (n);
		context.projectTimeSamples = position;
		context.continousTimeSamples = position;
		const tresult res = processor->process (data);
		paramChanges.clearQueue ();
		position += n;
		if (res != kResultOk)
			return fail ("process() returned an error");
		double diff = 0.0;
		if (channels == 2)
			for (long s = 0; s < n; ++s)
			{
				const double d = std::fabs (static_cast<double> (out0[s]) - out1[s]);
				if (d > diff || std::isnan (d))
					diff = std::isnan (d) ? INFINITY : d;
			}
		reply ("{\"ok\":true,\"n\":" + std::to_string (n) + ",\"lr_max_diff\":" +
		       (std::isfinite (diff) ? num (diff) : std::string ("1e300")) + "}");
		std::fwrite (out0, sizeof (float), static_cast<size_t> (n), gOut);
		std::fflush (gOut);
	}

	void getState ()
	{
		if (!component)
			return fail ("no open instance");
		MemoryStream cs, es;
		if (component->getState (&cs) != kResultOk)
			return fail ("the component refused getState");
		std::string ctrl;
		if (controller && controller->getState (&es) == kResultOk)
			ctrl = b64encode (es.getData (), static_cast<size_t> (es.getSize ()));
		reply ("{\"ok\":true,\"component\":" +
		       quote (b64encode (cs.getData (), static_cast<size_t> (cs.getSize ()))) +
		       ",\"controller\":" + quote (ctrl) + "}");
	}

	void setState (Request& r)
	{
		if (!component)
			return fail ("no open instance");
		std::vector<char> c, e;
		if (!b64decode (r["component"].s, c) || !b64decode (r["controller"].s, e))
			return fail ("bad base64");
		// State is applied while inactive, as a host loading a project does.
		deactivate ();
		MemoryStream cs (c.data (), static_cast<TSize> (c.size ()));
		if (component->setState (&cs) != kResultOk)
			return fail ("the component refused setState");
		if (controller)
		{
			MemoryStream cs2 (c.data (), static_cast<TSize> (c.size ()));
			controller->setComponentState (&cs2);
			if (!e.empty ())
			{
				MemoryStream es (e.data (), static_cast<TSize> (e.size ()));
				controller->setState (&es);
			}
		}
		if (component->setActive (true) != kResultOk)
			return fail ("the plugin refused activation");
		processor->setProcessing (true);
		active = true;
		reply ("{\"ok\":true}");
	}

	void latency ()
	{
		if (!processor)
			return fail ("no open instance");
		reply ("{\"ok\":true,\"latency\":" + num (processor->getLatencySamples ()) + "}");
	}

	void reset ()
	{
		if (!component)
			return fail ("no open instance");
		deactivate ();
		if (component->setActive (true) != kResultOk)
			return fail ("the plugin refused activation");
		processor->setProcessing (true);
		active = true;
		position = 0;
		reply ("{\"ok\":true}");
	}

	void close ()
	{
		deactivate ();
		data.unprepare ();
		processor = nullptr;
		controller = nullptr;
		component = nullptr;
		provider = nullptr;
		position = 0;
	}

private:
	void deactivate ()
	{
		if (active && processor && component)
		{
			processor->setProcessing (false);
			component->setActive (false);
		}
		active = false;
	}

	bool setupBuses (const std::string& want)
	{
		const int32 nIn = component->getBusCount (kAudio, kInput);
		const int32 nOut = component->getBusCount (kAudio, kOutput);
		if (nIn < 1 || nOut < 1)
			return false;
		std::vector<SpeakerArrangement> ins (nIn), outs (nOut);
		for (int32 i = 0; i < nIn; ++i)
			processor->getBusArrangement (kInput, i, ins[i]);
		for (int32 i = 0; i < nOut; ++i)
			processor->getBusArrangement (kOutput, i, outs[i]);
		std::vector<SpeakerArrangement> tries;
		if (want != "stereo")
			tries.push_back (SpeakerArr::kMono);
		if (want != "mono")
			tries.push_back (SpeakerArr::kStereo);
		channels = 0;
		for (auto arr : tries)
		{
			ins[0] = arr;
			outs[0] = arr;
			if (processor->setBusArrangements (ins.data (), nIn, outs.data (), nOut) == kResultTrue)
			{
				SpeakerArrangement gotIn = 0, gotOut = 0;
				processor->getBusArrangement (kInput, 0, gotIn);
				processor->getBusArrangement (kOutput, 0, gotOut);
				if (gotIn == arr && gotOut == arr)
				{
					channels = SpeakerArr::getChannelCount (arr);
					break;
				}
			}
		}
		if (!channels)
			return false;
		// Main buses on, every other bus (sidechains, extra outputs) off.
		for (int32 i = 0; i < nIn; ++i)
			component->activateBus (kAudio, kInput, i, i == 0);
		for (int32 i = 0; i < nOut; ++i)
			component->activateBus (kAudio, kOutput, i, i == 0);
		return true;
	}

	VST3::Hosting::Module::Ptr module;
	std::vector<VST3::Hosting::ClassInfo> classes;
	IPtr<PlugProvider> provider;
	IPtr<IComponent> component;
	IPtr<IEditController> controller;
	IPtr<IAudioProcessor> processor;
	HostProcessData data;
	ParameterChanges paramChanges {64};
	ProcessContext context {};
	double sampleRate {48000.0};
	int32 maxBlock {4096};
	int channels {0};
	bool active {false};
	int64 position {0};
};

} // namespace

int main ()
{
	// Keep the protocol on a private copy of stdout and send everything else
	// written to stdout (by the plugin) to stderr.
	const int protoFd = dup (STDOUT_FILENO);
	if (protoFd < 0 || dup2 (STDERR_FILENO, STDOUT_FILENO) < 0)
		return 3;
	gOut = fdopen (protoFd, "wb");
	if (!gOut)
		return 3;

	static IPtr<HostApplication> app = owned (new HostApplication ());
	PluginContextFactory::instance ().setPluginContext (app);

	auto host = std::make_unique<Host> ();
	std::string line;
	int ch;
	for (;;)
	{
		line.clear ();
		while ((ch = std::fgetc (stdin)) != EOF && ch != '\n')
			line += static_cast<char> (ch);
		if (ch == EOF && line.empty ())
			break;
		Request r;
		if (!parseRequest (line, r) || !r.count ("cmd"))
		{
			fail ("malformed request");
			continue;
		}
		const std::string cmd = r["cmd"].s;
		if (cmd == "hello")
			reply ("{\"ok\":true,\"protocol\":" + std::to_string (kProtocol) + "}");
		else if (cmd == "load")
			host->load (r["path"].s);
		else if (cmd == "open")
			host->open (r);
		else if (cmd == "params")
			host->params ();
		else if (cmd == "set_param")
			host->setParam (r);
		else if (cmd == "value_of")
			host->valueOf (r);
		else if (cmd == "process")
			host->process (r);
		else if (cmd == "get_state")
			host->getState ();
		else if (cmd == "set_state")
			host->setState (r);
		else if (cmd == "latency")
			host->latency ();
		else if (cmd == "reset")
			host->reset ();
		else if (cmd == "quit")
		{
			host.reset ();
			reply ("{\"ok\":true}");
			break;
		}
		else
			fail ("unknown command");
	}
	return 0;
}
