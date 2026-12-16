#include "common.h"
#include "omni.h"
#include "audition.h"
#include "vision.h"
#include "base64.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
using json = nlohmann::json;
using std::string;
using std::vector;
using Tokens = vector<llama_token>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
constexpr int context_size = 16384;
constexpr int batch_size = 512;
constexpr int threads = 6;
constexpr const char *displays[] = {"upper", "lower"};

constexpr char system_prompt[] =
    "<|im_start|>system\nStreaming Duplex Conversation! "
    "Control two physical screens from live video and English or Italian speech or typed requests. "
    "Use upper for the top screen and lower for the bottom screen. Default to lower if unspecified. "
    "Always describe visual targets in concise English so the pointer can locate them in any app. "
    "Act as soon as the first step is clear, even mid-sentence. Follow corrections immediately. "
    "Output one call: click(lower, \"target\"), double_click, right_click, move, drag(lower, \"from\", \"to\"), "
    "scroll(lower, \"up\" or \"down\"), type(\"text\"), press(\"keys\"), focus(\"app\"), or say(\"answer\"). "
    "For drawing lines between points or moving a slider, use drag(disp, \"start\", \"end\"). "
    "Use press(\"space\"), arrow keys, or shortcuts when keyboard control fits. "
    "Use cancel() only for an explicit request to stop or abort (basta, ferma, annulla). "
    "Use idle() for silence, ambient noise, unrelated conversation, incomplete speech without a clear step, "
    "or trailing silence after [done]. Never repeat a completed action.\n<|im_end|>\n";

constexpr char instruct[] =
    "<|im_end|>\n<|im_start|>user\nUse ONLY the latest upper/lower screen images and the user's latest speech. "
    "Output ONE next executable call using concise English target descriptions, or idle() if unfinished, "
    "unrelated, or already done.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

constexpr char grammar[] = R"gbnf(root ::= "idle()" | "cancel()" | ("click" | "double_click" | "right_click" | "move") "(" disp ", " arg ")" | "drag(" disp ", " arg ", " arg ")" | "scroll(" disp ", \"" ("up" | "down") "\")" | ("type" | "focus" | "say") "(" arg ")" | "press(" keycombo ")"
disp ::= "upper" | "lower"
arg ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\nt])+ "\""
keycombo ::= "\"" (mod "+")? (mod "+")? key "\""
mod ::= "ctrl" | "alt" | "shift" | "super"
key ::= [a-z0-9] | "enter" | "return" | "tab" | "space" | "backspace" | "delete" | "escape" | "home" | "end" | "pageup" | "pagedown" | "left" | "right" | "up" | "down" | "f1" | "f2" | "f3" | "f4" | "f5" | "f6" | "f7" | "f8" | "f9" | "f10" | "f11" | "f12" | "[" | "]" | "-" | "=" | "/" | "." | ","
)gbnf";

void require(bool ok, const string &message) {
    if (!ok) throw std::runtime_error(message);
}

double now_ms() {
    timespec ts{};
    require(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "monotonic clock unavailable");
    return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
}

FILE *wire = stdout;

void emit(json event) {
    event["ts_ms"] = now_ms();
    const auto line = event.dump(-1, ' ', false, json::error_handler_t::replace);
    std::fprintf(wire, "%s\n", line.c_str());
    std::fflush(wire);
}

json parse_action(const string &raw) {
    const auto open = raw.find('(');
    if (open == string::npos || raw.back() != ')') return nullptr;
    const auto op = raw.substr(0, open);
    auto body = raw.substr(open + 1, raw.size() - open - 2);
    json display = nullptr;
    json args = json::array();
    if (op == "idle" || op == "cancel") {
        if (!body.empty()) return nullptr;
    } else {
        if (op == "click" || op == "double_click" || op == "right_click" ||
            op == "move" || op == "drag" || op == "scroll") {
            const auto sep = body.find(", ");
            if (sep == string::npos) return nullptr;
            display = body.substr(0, sep);
            if (display != "upper" && display != "lower") return nullptr;
            body.erase(0, sep + 2);
        } else if (op != "type" && op != "press" && op != "focus" && op != "say") {
            return nullptr;
        }
        args = json::parse("[" + body + "]", nullptr, false);
        if (!args.is_array() || args.size() != (op == "drag" ? 2u : 1u)) return nullptr;
        string canonical;
        for (const auto &arg : args) {
            if (!arg.is_string() || arg == "") return nullptr;
            for (unsigned char c : arg.get_ref<const string &>())
                if (c < 0x20 && c != '\n' && c != '\t') return nullptr;
            if (!canonical.empty()) canonical += ", ";
            canonical += arg.dump();
        }
        if (body != canonical) return nullptr;
        if (op == "scroll" && args[0] != "up" && args[0] != "down") return nullptr;
    }
    return {{"event", "action"}, {"op", op}, {"display", display}, {"args", args}, {"call", raw}};
}

audition_audio_u8 make_wav(const string &pcm) {
    require(!pcm.empty() && pcm.size() % 2 == 0 && pcm.size() <= 30 * 32000, "invalid PCM16 chunk");
    audition_audio_u8 wav{};
    auto &b = wav.buf;
    b.resize(44 + pcm.size());
    auto put = [&](int offset, uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) b[offset + i] = uint8_t(value >> (8 * i));
    };
    std::memcpy(b.data(), "RIFF", 4);
    put(4, 36 + pcm.size(), 4);
    std::memcpy(b.data() + 8, "WAVEfmt ", 8);
    put(16, 16, 4);
    put(20, 1, 2);
    put(22, 1, 2);
    put(24, 16000, 4);
    put(28, 32000, 4);
    put(32, 2, 2);
    put(34, 16, 2);
    std::memcpy(b.data() + 36, "data", 4);
    put(40, pcm.size(), 4);
    std::memcpy(b.data() + 44, pcm.data(), pcm.size());
    return wav;
}

int slot(const json &msg) {
    const auto &name = msg.at("display");
    require(name == "upper" || name == "lower", "invalid display");
    return name == "upper" ? 0 : 1;
}

class Inbox {
    std::mutex mutex;
    std::condition_variable available;
    std::deque<json> queue;
    // Deque references remain valid across pushes at either end.
    std::array<json *, 2> queued_frames{};

public:
    void push(json msg) {
        std::lock_guard lock(mutex);
        if (msg.at("op") == "frame") {
            auto &pending = queued_frames[slot(msg)];
            if (pending) {
                *pending = std::move(msg);
                return;
            }
            queue.push_back(std::move(msg));
            pending = &queue.back();
        } else {
            queue.push_back(std::move(msg));
        }
        available.notify_one();
    }

    json pop() {
        std::unique_lock lock(mutex);
        available.wait(lock, [&] { return !queue.empty(); });
        auto msg = std::move(queue.front());
        if (msg.at("op") == "frame") queued_frames[slot(msg)] = nullptr;
        queue.pop_front();
        return msg;
    }
};

class Reader {
    Inbox &inbox;
    std::atomic<bool> stop{false};
    std::thread worker;

    bool line(const string &s) {
        if (s.empty()) return true;
        auto msg = json::parse(s);
        if (msg.at("op") == "close") return false;
        inbox.push(std::move(msg));
        return true;
    }

    void read_input() try {
        string pending;
        char buf[65536];
        while (!stop) {
            // Bound shutdown even if inference fails with stdin still open.
            pollfd input{STDIN_FILENO, POLLIN, 0};
            int rc = poll(&input, 1, 100);
            if (!rc || (rc < 0 && errno == EINTR)) continue;
            require(rc > 0, "stdin poll failed");
            auto n = read(STDIN_FILENO, buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            require(n >= 0, "stdin read failed");
            if (!n) {
                line(pending);
                break;
            }
            pending.append(buf, n);
            size_t start = 0, end;
            while ((end = pending.find('\n', start)) != string::npos) {
                if (!line(pending.substr(start, end - start))) {
                    inbox.push({{"op", "close"}});
                    return;
                }
                start = end + 1;
            }
            pending.erase(0, start);
        }
        inbox.push({{"op", "close"}});
    } catch (const std::exception &e) {
        inbox.push({{"op", "error"}, {"message", e.what()}});
    }

public:
    explicit Reader(Inbox &q) : inbox(q), worker(&Reader::read_input, this) {}
    ~Reader() {
        stop = true;
        worker.join();
    }
};

struct AudioWindow {
    int width = 0;
    int used = 0;

    bool needs_reset(int next) const {
        return used && (width != next || used + next >= 1500);
    }
};

struct Display {
    vector<float> embedding;
    bool pending = false;
    Tokens label;
};

class Engine {
    omni_context &omni;
    llama_context *ctx;
    const llama_vocab *vocab;
    llama_memory_t mem;
    int dim;
    float threshold = 0.0f;
    int force_listen_remaining = 2;
    Sampler sampler{llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free};
    Tokens blocked, suffix;
    llama_token unit, unitend, listen, speak, pad, turn, image_end;
    int pos = 0, n_keep = 0;
    std::deque<int> unit_ends;
    Display screens[2];
    AudioWindow audio;

    Tokens tokenize(const string &s, bool special = false) const {
        return common_tokenize(ctx, s, false, special);
    }

    llama_token marker(const string &s) const {
        auto ids = tokenize(s, true);
        require(ids.size() == 1, "invalid marker " + s);
        return ids.front();
    }

    void feed(int seq, int &cursor, const Tokens &ids, bool last = false,
              const vector<float> &embedding = {}) {
        const int count = embedding.empty() ? int(ids.size()) : int(embedding.size() / dim);
        require(count <= context_size - cursor, "context capacity exceeded");
        for (int offset = 0; offset < count; offset += batch_size) {
            int n = std::min(batch_size, count - offset);
            auto batch = llama_batch_init(n, embedding.empty() ? 0 : dim, 1);
            batch.n_tokens = n;
            if (embedding.empty()) std::copy_n(ids.data() + offset, n, batch.token);
            else std::copy_n(embedding.data() + offset * dim, n * dim, batch.embd);
            for (int i = 0; i < n; ++i) {
                batch.pos[i] = cursor + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = seq;
                batch.logits[i] = last && offset + i == count - 1;
            }
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            require(rc == 0, "llama_decode failed " + std::to_string(rc));
            cursor += n;
        }
    }

    void compact() {
        if (pos <= 11000) return;
        llama_synchronize(ctx);
        // The previous end (or n_keep) is the start of each complete unit.
        int cut = n_keep;
        while (pos - (cut - n_keep) > 6500) {
            cut = unit_ends.front();
            unit_ends.pop_front();
        }
        int removed = cut - n_keep;
        require(llama_memory_seq_rm(mem, 0, n_keep, cut), "KV removal failed");
        llama_memory_seq_add(mem, 0, cut, pos, -removed);
        pos -= removed;
        for (int &end : unit_ends) end -= removed;
        for (auto &screen : screens) screen.pending = !screen.embedding.empty();
    }

    void reset_audio() {
        audition_whisper_clear_kv_cache(omni.ctx_audio);
        audio = {};
    }

    vector<float> encode_audio(const json &msg) {
        auto wav = make_wav(base64::decode(msg.at("pcm_b64").get_ref<const string &>()));
        audition_audio_f32 *raw = nullptr;
        require(audition_audio_preprocess(omni.ctx_audio, &wav, &raw) && raw, "audio preprocessing failed");
        audition_audio_f32_ptr mel(raw);
        // Whisper indexes past chunks by the current post-convolution width.
        int width = mel->nx / 2;
        require(width > 0 && width <= 1500, "invalid audio width");
        if (audio.needs_reset(width)) reset_audio();
        int n = audition_n_output_tokens(omni.ctx_audio, mel.get());
        require(n > 0 && n <= 300, "invalid audio embedding count");
        vector<float> out(n * dim);
        require(audition_audio_encode(omni.ctx_audio, threads, mel.get(), out.data()), "audio encoding failed");
        audio.width = width;
        audio.used += width;
        return out;
    }

    void encode_frame(const json &msg) {
        int i = slot(msg);
        auto jpeg = base64::decode(msg.at("jpeg_b64").get_ref<const string &>());
        require(!jpeg.empty() && jpeg.size() <= INT_MAX, "invalid JPEG size");
        std::unique_ptr<omni_embed, decltype(&omni_embed_free)> image(
            omni_image_embed_make_with_bytes(omni.ctx_vision, threads,
                reinterpret_cast<const unsigned char *>(jpeg.data()), int(jpeg.size())), omni_embed_free);
        require(image && image->embed && image->n_pos == 64, "invalid image embedding");
        screens[i].embedding.assign(image->embed, image->embed + image->n_pos * dim);
        screens[i].pending = true;
    }

    void feed_screens() {
        for (auto &screen : screens) {
            if (!screen.pending) continue;
            feed(0, pos, screen.label);
            feed(0, pos, {}, false, screen.embedding);
            feed(0, pos, {image_end});
            screen.pending = false;
        }
    }

    json decode() {
        emit({{"event", "reasoning"}});
        llama_memory_seq_cp(mem, 0, 1, 0, pos);
        require(llama_memory_seq_pos_max(mem, 1) == pos - 1, "KV fork failed");
        int branch = pos;
        feed(1, branch, suffix, true);
        llama_sampler_reset(sampler.get());
        string raw;
        json action;
        bool emitted_first = false;
        for (int i = 0; i < 64; ++i) {
            auto logits = llama_get_logits_ith(ctx, -1);
            require(logits != nullptr, "missing action logits");
            for (auto id : blocked) logits[id] = -INFINITY;
            auto id = llama_sampler_sample(sampler.get(), ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            raw += common_token_to_piece(ctx, id, true);
            if (!emitted_first && string("idle()").rfind(raw, 0) != 0) {
                emit({{"event", "first_token"}, {"token", id}});
                emitted_first = true;
            }
            if (!raw.empty() && raw.back() == ')') {
                action = parse_action(raw);
                if (!action.is_null()) break;
            }
            if (i < 63) feed(1, branch, {id}, true);
        }
        require(llama_memory_seq_rm(mem, 1, 0, -1), "KV fork cleanup failed");
        return action.is_null() ? parse_action("idle()") : action;
    }

    void finish(bool typed) {
        double start = now_ms();
        json margin = nullptr;
        bool fire = typed;
        if (!typed) {
            auto logits = llama_get_logits_ith(ctx, -1);
            require(logits != nullptr, "missing gate logits");
            logits[pad] = -INFINITY;
            float diff = logits[speak] - logits[listen];
            require(std::isfinite(diff), "invalid gate logits");
            margin = diff;
            if (force_listen_remaining > 0) {
                --force_listen_remaining;
                fire = false;
            } else {
                fire = diff > threshold;
            }
        }
        auto action = fire ? decode() : parse_action("idle()");
        action["gate_margin"] = margin;
        if (action["op"] == "idle") {
            feed(0, pos, {listen, unitend});
            if (audio.used >= 1250) reset_audio();
            action["decode_ms"] = now_ms() - start;
            emit(action);
        } else {
            action["decode_ms"] = now_ms() - start;
            emit(action);
            auto ids = tokenize(action.at("call").get_ref<const string &>());
            ids.insert(ids.begin(), speak);
            ids.push_back(turn);
            ids.push_back(unitend);
            feed(0, pos, ids);
        }
    }

public:
    explicit Engine(omni_context &o) : omni(o), ctx(o.ctx_llama),
        vocab(llama_model_get_vocab(llama_get_model(ctx))), mem(llama_get_memory(ctx)),
        dim(llama_model_n_embd(llama_get_model(ctx))) {
        require(llama_n_seq_max(ctx) == 2 && llama_n_ctx(ctx) == context_size && llama_memory_can_shift(mem),
                "expected two shiftable sequences in a unified 16384-token context");
        require(vision_n_mmproj_embd(o.ctx_vision) == dim && audition_n_mmproj_embd(o.ctx_audio) == dim,
                "incompatible media projectors");
        vision_set_max_slice_nums(o.ctx_vision, 1);
        if (const char *s = std::getenv("FREEFALL_OMNI_GATE_MARGIN")) {
            char *end = nullptr;
            threshold = std::strtof(s, &end);
            require(end != s && !*end && std::isfinite(threshold), "invalid FREEFALL_OMNI_GATE_MARGIN");
        }
        if (const char *s = std::getenv("FREEFALL_OMNI_FORCE_LISTEN")) {
            char *end = nullptr;
            long v = std::strtol(s, &end, 10);
            require(end != s && !*end && v >= 0 && v <= 10, "invalid FREEFALL_OMNI_FORCE_LISTEN");
            force_listen_remaining = int(v);
        }
        auto g = llama_sampler_init_grammar(vocab, grammar, "root");
        require(g != nullptr, "invalid action grammar");
        llama_sampler_chain_add(sampler.get(), g);
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        unit = marker("<unit>");
        unitend = marker("</unit>");
        listen = marker("<|listen|>");
        speak = marker("<|speak|>");
        pad = marker("<|tts_pad|>");
        turn = marker("<|turn_eos|>");
        image_end = marker("</image>");
        auto imend = marker("<|im_end|>");
        for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            if (!llama_vocab_is_eog(vocab, id) && (llama_vocab_is_control(vocab, id) || id >= imend - 2))
                blocked.push_back(id);
        }
        for (int i = 0; i < 2; ++i) screens[i].label = tokenize(string(displays[i]) + ":<image>", true);
        suffix = tokenize(instruct, true);
        feed(0, pos, tokenize(system_prompt, true));
        n_keep = pos;
        llama_synchronize(ctx);
    }

    void ingest(const json &msg) {
        const auto &op = msg.at("op").get_ref<const string &>();
        if (op == "error") throw std::runtime_error(msg.at("message").get<string>());
        json media = {{"event", "media_in"}, {"kind", op}};
        if (op == "frame") media["display"] = msg.at("display");
        emit(media);
        double start = now_ms();
        if (op == "frame") {
            encode_frame(msg);
            emit({{"event", "ingest_done"}, {"kind", op}, {"display", msg.at("display")},
                  {"ms_vpm", now_ms() - start}, {"ms_apm", 0}, {"ms_prefill", 0}, {"kv_pos", pos}});
            return;
        }
        vector<float> audio_embed;
        Tokens text;
        if (op == "audio") audio_embed = encode_audio(msg);
        else if (op == "text") text = tokenize("User typed: " + msg.at("text").get<string>());
        else if (op == "note") text = tokenize(msg.at("text").get_ref<const string &>());
        else if (op == "cancel") text = tokenize("[cancelled by user]");
        else throw std::runtime_error("unknown operation " + op);
        double prefill = now_ms();
        require(text.size() + pos + suffix.size() + 512 <= context_size, "text exceeds context capacity");
        feed(0, pos, {unit});
        if (op == "audio" || op == "text") feed_screens();
        if (op == "audio") feed(0, pos, {}, true, audio_embed);
        else feed(0, pos, text);
        if (op == "note" || op == "cancel") {
            feed(0, pos, {listen, unitend});
            if (op == "cancel" || audio.used >= 1250) reset_audio();
        }
        llama_synchronize(ctx);
        emit({{"event", "ingest_done"}, {"kind", op}, {"ms_vpm", 0},
              {"ms_apm", op == "audio" ? prefill - start : 0}, {"ms_prefill", now_ms() - prefill}, {"kv_pos", pos}});
        if (op == "audio" || op == "text") finish(op == "text");
        unit_ends.push_back(pos);
        compact();
    }
};

void self_test() {
    const string pcm("\x00\x80\xff\x7f", 4);
    require(base64::decode(base64::encode(pcm)) == pcm, "base64 round-trip");
    auto wav = make_wav(pcm);
    const uint8_t expected[] = {
        'R','I','F','F',40,0,0,0,'W','A','V','E','f','m','t',' ',16,0,0,0,
        1,0,1,0,0x80,0x3e,0,0,0x00,0x7d,0,0,2,0,16,0,'d','a','t','a',4,0,0,0,
        0x00,0x80,0xff,0x7f
    };
    require(wav.buf.size() == sizeof(expected) && !std::memcmp(wav.buf.data(), expected, sizeof(expected)),
            "PCM16LE WAV");
    const double t = now_ms();
    require(std::isfinite(t) && t >= 0 && now_ms() >= t, "monotonic timestamps");
    Sampler parsed(llama_sampler_init_grammar(nullptr, grammar, "root"), llama_sampler_free);
    require(parsed != nullptr, "GBNF syntax");
    auto check = [](const string &call, const string &op, const json &display, const vector<string> &args) {
        auto event = parse_action(call);
        require(event == json{{"event", "action"}, {"op", op}, {"display", display},
                              {"call", call}, {"args", args}}, "invalid action " + call);
        event["ts_ms"] = now_ms();
        event["decode_ms"] = 0.1;
        event["gate_margin"] = -0.75;
        const auto line = event.dump();
        require(line.find('\n') == string::npos && json::parse(line) == event, "NDJSON serialization");
    };
    check("idle()", "idle", nullptr, {});
    check("cancel()", "cancel", nullptr, {});
    for (string op : {"click", "double_click", "right_click", "move"})
        check(op + "(lower, \"blue button\")", op, "lower", {"blue button"});
    check(R"call(drag(upper, "A, B", "C"))call", "drag", "upper", {"A, B", "C"});
    check(R"call(scroll(lower, "up"))call", "scroll", "lower", {"up"});
    check(R"call(scroll(upper, "down"))call", "scroll", "upper", {"down"});
    check(R"call(type("Dì \"ciao\"\nlinea\t\\fine"))call", "type", nullptr, {"Dì \"ciao\"\nlinea\t\\fine"});
    check(R"call(press("ctrl+a"))call", "press", nullptr, {"ctrl+a"});
    check(R"call(focus("workspace 2"))call", "focus", nullptr, {"workspace 2"});
    check(R"call(say("Sì!"))call", "say", nullptr, {"Sì!"});
    for (auto bad : {"", "idle(", "cancel(x)", "click(left, \"x\")", "drag(upper, \"x\")",
                     "type(\"\")", "say(1)", "say(\"\\r\")", "scroll(lower, \"left\")", "type(\"x\") idle()"})
        require(parse_action(bad).is_null(), "accepted invalid call");
    Inbox inbox;
    for (int n : {1, 2}) {
        for (auto display : displays) inbox.push({{"op", "frame"}, {"display", display}, {"n", n}});
        inbox.push({{"op", "audio"}, {"n", n}});
    }
    for (auto display : displays) {
        auto frame = inbox.pop();
        require(frame.at("n") == 2 && frame.at("display") == display, "frame coalescing");
    }
    for (int n : {1, 2}) require(inbox.pop().at("n") == n, "audio ordering");
    AudioWindow window{25, 1250};
    require(!window.needs_reset(25) && window.needs_reset(50) && AudioWindow{25, 1475}.needs_reset(25),
            "Whisper cache reset");
    std::puts("freefall-omni self-test passed (CPU only, 12 operations)");
}

void run() {
    ggml_time_init();
    common_init();
    string base;
    if (const char *dir = std::getenv("FREEFALL_OMNI_MODEL_DIR")) base = dir;
    if (base.empty()) {
        auto home = std::getenv("HOME");
        require(home && *home, "set HOME or FREEFALL_OMNI_MODEL_DIR");
        base = string(home) + "/.freefall/models/MiniCPM-o-4_5";
    }
    common_params p;
    p.model.path = base + "/MiniCPM-o-4_5-Q4_K_M.gguf";
    p.vpm_model = base + "/vision/MiniCPM-o-4_5-vision-F16.gguf";
    p.apm_model = base + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    p.n_parallel = 2;
    p.kv_unified = true;
    p.n_ctx = context_size;
    p.n_batch = batch_size;
    p.n_gpu_layers = 99;
    p.cpuparams.n_threads = threads;
    p.sampling.seed = 42;
    p.sampling.temp = 0;
    std::unique_ptr<omni_context, decltype(&omni_free)> omni(
        omni_init(&p, 2, false, "", -1, "gpu", true, nullptr, nullptr, ""), omni_free);
    require(omni && omni->ctx_audio && omni->ctx_vision && omni->ctx_llama, "MiniCPM initialization failed");
    Engine engine(*omni);
    Inbox inbox;
    Reader reader(inbox);
    emit({{"event", "ready"}});
    for (;;) {
        auto msg = inbox.pop();
        if (msg.at("op") == "close") return;
        engine.ingest(msg);
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 2 && string(argv[1]) == "--self-test") {
        self_test();
        return 0;
    }
    require(argc == 1, "usage: freefall-omni [--self-test]");
    // The upstream library prints diagnostics directly to stdout.
    FILE *events = fdopen(dup(STDOUT_FILENO), "w");
    require(events && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "cannot isolate event stream");
    wire = events;
    run();
    std::fclose(wire);
    return 0;
} catch (const std::exception &e) {
    emit({{"event", "error"}, {"message", e.what()}});
    return 1;
}
