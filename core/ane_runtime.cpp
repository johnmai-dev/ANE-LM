// ane_runtime.cpp — ANE compile/load/eval wrapper + MIL kernel generation (pure C++)
// Uses _ANEInMemoryModel via private AppleNeuralEngine.framework through ObjC runtime C API
#include <objc/objc.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <dlfcn.h>
#include <IOSurface/IOSurface.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <ftw.h>
#include <mach/mach_time.h>
#include "ane_runtime.h"
#include <ane_lm/common.h>

extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void  objc_autoreleasePoolPop(void*);

namespace ane_lm {

// ============ ObjC runtime helpers ============

static inline SEL    sel(const char* n) { return sel_registerName(n); }
static inline Class  cls(const char* n) { return (Class)objc_getClass(n); }

static id ns_str(const char* s) {
    return ((id(*)(Class,SEL,const char*))objc_msgSend)(cls("NSString"), sel("stringWithUTF8String:"), s);
}
static const char* to_cstr(id s) {
    if (!s) return "";
    return ((const char*(*)(id,SEL))objc_msgSend)(s, sel("UTF8String"));
}
static id ns_int(int v) {
    return ((id(*)(Class,SEL,int))objc_msgSend)(cls("NSNumber"), sel("numberWithInt:"), v);
}
static id ns_ulong(unsigned long v) {
    return ((id(*)(Class,SEL,unsigned long))objc_msgSend)(cls("NSNumber"), sel("numberWithUnsignedLong:"), v);
}
static id ns_data_nocopy(void* p, unsigned long len) {
    return ((id(*)(Class,SEL,void*,unsigned long,bool))objc_msgSend)(
        cls("NSData"), sel("dataWithBytesNoCopy:length:freeWhenDone:"), p, len, true);
}
static id ns_data(const void* p, unsigned long len) {
    return ((id(*)(Class,SEL,const void*,unsigned long))objc_msgSend)(
        cls("NSData"), sel("dataWithBytes:length:"), p, len);
}
static id ns_dict(id* keys, id* values, unsigned long count) {
    return ((id(*)(Class,SEL,id*,id*,unsigned long))objc_msgSend)(
        cls("NSDictionary"), sel("dictionaryWithObjects:forKeys:count:"), values, keys, count);
}
static id ns_empty_dict() {
    return ((id(*)(Class,SEL))objc_msgSend)(cls("NSDictionary"), sel("dictionary"));
}
static id ns_mutable_array(unsigned long cap) {
    return ((id(*)(Class,SEL,unsigned long))objc_msgSend)(
        cls("NSMutableArray"), sel("arrayWithCapacity:"), cap);
}
static void ns_array_add(id arr, id obj) {
    ((void(*)(id,SEL,id))objc_msgSend)(arr, sel("addObject:"), obj);
}
static id objc_retain_obj(id o) { return ((id(*)(id,SEL))objc_msgSend)(o, sel("retain")); }
static void objc_release_obj(id o) { if (o) ((void(*)(id,SEL))objc_msgSend)(o, sel("release")); }

// ============ C file helpers ============

static void mkdir_p(const std::string& path) {
    std::string tmp;
    for (size_t i = 0; i < path.size(); i++) {
        tmp += path[i];
        if (path[i] == '/' || i == path.size() - 1)
            mkdir(tmp.c_str(), 0755);
    }
}
static void write_file(const std::string& path, const void* data, size_t len) {
    FILE* f = fopen(path.c_str(), "wb");
    if (f) { fwrite(data, 1, len, f); fclose(f); }
}
static bool file_exists(const std::string& path) {
    return access(path.c_str(), F_OK) == 0;
}
static int nftw_rm_cb(const char* fpath, const struct stat*, int, struct FTW*) {
    return remove(fpath);
}
static void remove_dir(const std::string& path) {
    nftw(path.c_str(), nftw_rm_cb, 64, FTW_DEPTH | FTW_PHYS);
}

// ============ ANEKernel struct ============

struct ANEKernel {
    id model;           // _ANEInMemoryModel (retained)
    IOSurfaceRef* ioInputs;
    IOSurfaceRef* ioOutputs;
    id request;         // _ANERequest (retained)
    std::string tmpDir;
    int nInputs, nOutputs;
    size_t* inputBytes;
    size_t* outputBytes;
    // Composite kernels (macOS 27.3 workaround, see ane_compile_fused_ffn):
    // kind 0 = single ANE model above; 1 = FFN split (gate+up, CPU SiLU, down);
    // 2 = fused_3 split (a+b, then c). Sub-kernels are kind 0.
    int kind = 0;
    ANEKernel* sub1 = nullptr;
    ANEKernel* sub2 = nullptr;
    int dim_a = 0, dim_b = 0, dim_c = 0;  // FFN: dim, inter, - ; fused_3: a,b,c out
    std::vector<float> scratch;
};

// ============ Global state ============

static Class g_ANEDesc = nullptr, g_ANEInMem = nullptr, g_ANEReq = nullptr, g_ANEIO = nullptr;
static bool g_ane_ok = false;
static int g_compile_count = 0;
static bool g_ane_persist_cache = true;
static int g_ane_cache_load_count = 0;
static bool g_ane_stats_enabled = false;
static ANEStats g_ane_stats;

void ane_set_stats_enabled(bool enabled) { g_ane_stats_enabled = enabled; }
void ane_reset_stats() { g_ane_stats = ANEStats{}; }
ANEStats ane_stats() { return g_ane_stats; }

static double ane_now_ms() {
    static mach_timebase_info_data_t tb;
    static std::once_flag once;
    std::call_once(once, []() { mach_timebase_info(&tb); });
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

void ane_set_persist_cache(bool enabled) { g_ane_persist_cache = enabled; }
int ane_compile_count() { return g_compile_count; }
int ane_cache_loads() { return g_ane_cache_load_count; }

static std::string g_marker_root;
static std::once_flag g_marker_once;

static const std::string& ane_marker_root_dir() {
    std::call_once(g_marker_once, []() {
        const char* home = getenv("HOME");
        g_marker_root = std::string(home ? home : "/tmp") + "/Library/Caches/ane_lm/compiled_markers";
    });
    return g_marker_root;
}

static void ane_remove_compile_dir(const std::string& td, bool force_remove) {
    if (force_remove || !g_ane_persist_cache) remove_dir(td);
}

static std::once_flag g_ane_once;

void ane_init() {
    std::call_once(g_ane_once, []() {
        void* handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!handle) {
            fprintf(stderr, "Warning: Failed to load AppleNeuralEngine.framework: %s\n", dlerror());
            return;
        }
        g_ANEDesc  = cls("_ANEInMemoryModelDescriptor");
        g_ANEInMem = cls("_ANEInMemoryModel");
        g_ANEReq   = cls("_ANERequest");
        g_ANEIO    = cls("_ANEIOSurfaceObject");
        if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) {
            fprintf(stderr, "Warning: ANE private classes not found\n");
            g_ANEDesc = g_ANEInMem = g_ANEReq = g_ANEIO = nullptr;
            return;
        }
        g_ane_ok = true;
    });
}

bool ane_available() { ane_init(); return g_ane_ok; }

// ============ IOSurface helpers ============

static IOSurfaceRef ane_create_surface(size_t bytes) {
    if (bytes == 0) bytes = 4;
    id keys[] = {
        (id)kIOSurfaceWidth, (id)kIOSurfaceHeight, (id)kIOSurfaceBytesPerElement,
        (id)kIOSurfaceBytesPerRow, (id)kIOSurfaceAllocSize, (id)kIOSurfacePixelFormat
    };
    id values[] = {
        ns_ulong(bytes), ns_int(1), ns_int(1),
        ns_ulong(bytes), ns_ulong(bytes), ns_int(0)
    };
    id dict = ns_dict(keys, values, 6);
    return IOSurfaceCreate((CFDictionaryRef)dict);
}

static bool ane_zero_surface(IOSurfaceRef surface) {
    if (IOSurfaceLock(surface, 0, NULL) != kIOReturnSuccess) {
        fprintf(stderr, "ANE: IOSurfaceLock failed while zeroing surface\n");
        return false;
    }
    memset(IOSurfaceGetBaseAddress(surface), 0, IOSurfaceGetAllocSize(surface));
    IOSurfaceUnlock(surface, 0, NULL);
    return true;
}

// ============ Weight blob builder ============

static id build_weight_blob(const uint16_t* bf16_data, int num_elements) {
    size_t wsize = (size_t)num_elements * 2;
    size_t total = 64 + 64 + wsize;
    uint8_t* buf = (uint8_t*)calloc(total, 1);

    buf[0] = 0x01; buf[4] = 0x02;
    uint8_t* chunk = buf + 64;
    chunk[0] = 0xEF; chunk[1] = 0xBE; chunk[2] = 0xAD; chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *(uint32_t*)(chunk + 8) = (uint32_t)wsize;
    *(uint32_t*)(chunk + 16) = 128;

    uint16_t* fp16 = (uint16_t*)(buf + 128);
    bf16_to_f16_vec(fp16, bf16_data, num_elements);

    return ns_data_nocopy(buf, total);
}

static id ns_weight_entry(id blob) {
    id keys[]   = { ns_str("offset"), ns_str("data") };
    id values[] = { ns_int(0), blob };
    return ns_dict(keys, values, 2);
}

static id build_weight_dict_1(const uint16_t* bf16, int numel, const char* name) {
    id blob = build_weight_blob(bf16, numel);
    char kbuf[128]; snprintf(kbuf, sizeof(kbuf), "@model_path/weights/%s.bin", name);
    id k = ns_str(kbuf); id v = ns_weight_entry(blob);
    return ns_dict(&k, &v, 1);
}

static id build_weight_dict_2(
    const uint16_t* bf16_a, int numel_a, const char* name_a,
    const uint16_t* bf16_b, int numel_b, const char* name_b)
{
    id ba = build_weight_blob(bf16_a, numel_a);
    id bb = build_weight_blob(bf16_b, numel_b);
    char ka[128], kb[128];
    snprintf(ka, sizeof(ka), "@model_path/weights/%s.bin", name_a);
    snprintf(kb, sizeof(kb), "@model_path/weights/%s.bin", name_b);
    id keys[]   = { ns_str(ka), ns_str(kb) };
    id values[] = { ns_weight_entry(ba), ns_weight_entry(bb) };
    return ns_dict(keys, values, 2);
}

[[maybe_unused]] static id build_weight_dict_3(
    const uint16_t* bf16_a, int numel_a, const char* name_a,
    const uint16_t* bf16_b, int numel_b, const char* name_b,
    const uint16_t* bf16_c, int numel_c, const char* name_c)
{
    id ba = build_weight_blob(bf16_a, numel_a);
    id bb = build_weight_blob(bf16_b, numel_b);
    id bc = build_weight_blob(bf16_c, numel_c);
    char ka[128], kb[128], kc[128];
    snprintf(ka, sizeof(ka), "@model_path/weights/%s.bin", name_a);
    snprintf(kb, sizeof(kb), "@model_path/weights/%s.bin", name_b);
    snprintf(kc, sizeof(kc), "@model_path/weights/%s.bin", name_c);
    id keys[]   = { ns_str(ka), ns_str(kb), ns_str(kc) };
    id values[] = { ns_weight_entry(ba), ns_weight_entry(bb), ns_weight_entry(bc) };
    return ns_dict(keys, values, 3);
}

// ============ MIL program generation ============

#define MIL_HEADER \
    "program(1.0)\n" \
    "[buildInfo = dict<tensor<string, []>, tensor<string, []>>({{\"coremlc-version\", \"3505.4.1\"}})]\n" \
    "{\n"

#define SP ANE_SPATIAL

static id mil_gen_matmul(int out_dim, int in_dim) {
    char buf[4096];
    int n = snprintf(buf, sizeof(buf),
        MIL_HEADER
        "    func main<ios16>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "        tensor<fp16, [%d, %d, 1, 1]> W = const()[name = tensor<string, []>(\"W\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<string, []> pt = const()[name = tensor<string, []>(\"pt\"), val = tensor<string, []>(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = tensor<string, []>(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = tensor<string, []>(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = tensor<string, []>(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, []> gr = const()[name = tensor<string, []>(\"gr\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = W, x = x)"
        "[name = tensor<string, []>(\"cv\")];\n"
        "    } -> (y);\n"
        "}\n",
        in_dim, SP,
        out_dim, in_dim, out_dim, in_dim,
        out_dim, SP);
    return ns_data(buf, n);
}

static id mil_gen_fused_2(int a_out, int b_out, int in_dim) {
    int total_out = a_out + b_out;
    char buf[8192];
    int n = snprintf(buf, sizeof(buf),
        MIL_HEADER
        "    func main<ios16>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wa = const()[name = tensor<string, []>(\"Wa\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wa.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wb = const()[name = tensor<string, []>(\"Wb\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wb.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<string, []> pt = const()[name = tensor<string, []>(\"pt\"), val = tensor<string, []>(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = tensor<string, []>(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = tensor<string, []>(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = tensor<string, []>(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, []> gr = const()[name = tensor<string, []>(\"gr\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [1, %d, 1, %d]> ya = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = Wa, x = x)"
        "[name = tensor<string, []>(\"ca\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> yb = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = Wb, x = x)"
        "[name = tensor<string, []>(\"cb\")];\n"
        "        tensor<bool, []> ci = const()[name = tensor<string, []>(\"ci\"), val = tensor<bool, []>(false)];\n"
        "        tensor<int32, []> ax = const()[name = tensor<string, []>(\"ax\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = concat(values = (ya, yb), axis = ax, "
        "interleave = ci)[name = tensor<string, []>(\"cc\")];\n"
        "    } -> (y);\n"
        "}\n",
        in_dim, SP,
        a_out, in_dim, a_out, in_dim,
        b_out, in_dim, b_out, in_dim,
        a_out, SP,
        b_out, SP,
        total_out, SP);
    return ns_data(buf, n);
}

[[maybe_unused]] static id mil_gen_fused_3(int a_out, int b_out, int c_out, int in_dim) {
    int total_out = a_out + b_out + c_out;
    char buf[8192];
    int n = snprintf(buf, sizeof(buf),
        MIL_HEADER
        "    func main<ios16>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wa = const()[name = tensor<string, []>(\"Wa\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wa.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wb = const()[name = tensor<string, []>(\"Wb\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wb.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wc = const()[name = tensor<string, []>(\"Wc\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wc.bin\"), "
        "offset = tensor<uint64, []>(64)))];\n"
        "        tensor<string, []> pt = const()[name = tensor<string, []>(\"pt\"), val = tensor<string, []>(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = tensor<string, []>(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = tensor<string, []>(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = tensor<string, []>(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, []> gr = const()[name = tensor<string, []>(\"gr\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [1, %d, 1, %d]> ya = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = Wa, x = x)"
        "[name = tensor<string, []>(\"ca\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> yb = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = Wb, x = x)"
        "[name = tensor<string, []>(\"cb\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> yc = conv(dilations = dl, groups = gr, "
        "pad = pd, pad_type = pt, strides = st, weight = Wc, x = x)"
        "[name = tensor<string, []>(\"cc\")];\n"
        "        tensor<bool, []> ci = const()[name = tensor<string, []>(\"ci\"), val = tensor<bool, []>(false)];\n"
        "        tensor<int32, []> ax = const()[name = tensor<string, []>(\"ax\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = concat(values = (ya, yb, yc), axis = ax, "
        "interleave = ci)[name = tensor<string, []>(\"ct\")];\n"
        "    } -> (y);\n"
        "}\n",
        in_dim, SP,
        a_out, in_dim, a_out, in_dim,
        b_out, in_dim, b_out, in_dim,
        c_out, in_dim, c_out, in_dim,
        a_out, SP,
        b_out, SP,
        c_out, SP,
        total_out, SP);
    return ns_data(buf, n);
}

[[maybe_unused]] static id mil_gen_fused_ffn(int dim, int inter_ch) {
    char buf[8192];
    int n = snprintf(buf, sizeof(buf),
        MIL_HEADER
        "    func main<ios16>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "        tensor<string, []> pt = const()[name = tensor<string, []>(\"pt\"), val = tensor<string, []>(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = tensor<string, []>(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = tensor<string, []>(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = tensor<string, []>(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, []> gr = const()[name = tensor<string, []>(\"gr\"), val = tensor<int32, []>(1)];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wg = const()[name = tensor<string, []>(\"Wg\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wg.bin\"), offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wu = const()[name = tensor<string, []>(\"Wu\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wu.bin\"), offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wd = const()[name = tensor<string, []>(\"Wd\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/wd.bin\"), offset = tensor<uint64, []>(64)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> gate = conv(dilations = dl, groups = gr, pad = pd, "
        "pad_type = pt, strides = st, weight = Wg, x = x)[name = tensor<string, []>(\"cg\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> up = conv(dilations = dl, groups = gr, pad = pd, "
        "pad_type = pt, strides = st, weight = Wu, x = x)[name = tensor<string, []>(\"cu\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> sig = sigmoid(x = gate)[name = tensor<string, []>(\"sg\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> silu = mul(x = gate, y = sig)[name = tensor<string, []>(\"sl\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> fused = mul(x = silu, y = up)[name = tensor<string, []>(\"fu\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> out = conv(dilations = dl, groups = gr, pad = pd, "
        "pad_type = pt, strides = st, weight = Wd, x = fused)[name = tensor<string, []>(\"cd\")];\n"
        "    } -> (out);\n"
        "}\n",
        dim, SP,
        inter_ch, dim, inter_ch, dim,
        inter_ch, dim, inter_ch, dim,
        dim, inter_ch, dim, inter_ch,
        inter_ch, SP, inter_ch, SP,
        inter_ch, SP, inter_ch, SP, inter_ch, SP,
        dim, SP);
    return ns_data(buf, n);
}

// ============ Core compile/eval/free ============

static ANEKernel* ane_compile_raw(id milText, id wdict,
                                   int nInputs, size_t* inputSizes,
                                   int nOutputs, size_t* outputSizes) {
    if (!ane_available()) return nullptr;

    void* local_pool = objc_autoreleasePoolPush();

    // Create descriptor
    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_ANEDesc, sel("modelWithMILText:weights:optionsPlist:"),
        milText, wdict ? wdict : ns_empty_dict(), (id)nullptr);
    if (!desc) {
        fprintf(stderr, "ANE: modelWithMILText failed\n");
        objc_autoreleasePoolPop(local_pool);
        return nullptr;
    }

    // Create in-memory model
    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
        g_ANEInMem, sel("inMemoryModelWithDescriptor:"), desc);
    if (!mdl) {
        fprintf(stderr, "ANE: inMemoryModelWithDescriptor returned nil\n");
        objc_autoreleasePoolPop(local_pool);
        return nullptr;
    }

    // Get hex identifier for cache key
    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, sel("hexStringIdentifier"));
    std::string modelId;
    if (hx) {
        bool isStr = ((bool(*)(id,SEL,Class))objc_msgSend)(hx, sel("isKindOfClass:"), cls("NSString"));
        if (isStr) {
            unsigned long len = ((unsigned long(*)(id,SEL))objc_msgSend)(hx, sel("length"));
            if (len > 0) modelId = to_cstr(hx);
        }
    }
    if (modelId.empty()) {
        id uuid = ((id(*)(Class,SEL))objc_msgSend)(cls("NSUUID"), sel("UUID"));
        id uuidStr = ((id(*)(id,SEL))objc_msgSend)(uuid, sel("UUIDString"));
        modelId = to_cstr(uuidStr);
    }

    const char* tmpenv = getenv("TMPDIR");
    std::string td = std::string(tmpenv ? tmpenv : "/tmp") + "/" + modelId;
    const std::string& markerRoot = ane_marker_root_dir();
    mkdir_p(markerRoot);
    std::string compiledMarker = markerRoot + "/" + modelId + ".ok";
    mkdir_p(td + "/weights");

    // Write MIL text to file
    const void* milBytes = ((const void*(*)(id,SEL))objc_msgSend)(milText, sel("bytes"));
    unsigned long milLen = ((unsigned long(*)(id,SEL))objc_msgSend)(milText, sel("length"));
    write_file(td + "/model.mil", milBytes, milLen);

    // Write weight files
    if (wdict) {
        id allKeys = ((id(*)(id,SEL))objc_msgSend)(wdict, sel("allKeys"));
        unsigned long keyCount = ((unsigned long(*)(id,SEL))objc_msgSend)(allKeys, sel("count"));
        for (unsigned long i = 0; i < keyCount; i++) {
            id key = ((id(*)(id,SEL,unsigned long))objc_msgSend)(allKeys, sel("objectAtIndex:"), i);
            std::string keyStr = to_cstr(key);
            std::string relPath = keyStr;
            size_t pos = relPath.find("@model_path/");
            if (pos != std::string::npos) relPath.erase(pos, strlen("@model_path/"));
            std::string fullPath = td + "/" + relPath;

            id entry = ((id(*)(id,SEL,id))objc_msgSend)(wdict, sel("objectForKey:"), key);
            id data = ((id(*)(id,SEL,id))objc_msgSend)(entry, sel("objectForKey:"), ns_str("data"));
            const void* dataBytes = ((const void*(*)(id,SEL))objc_msgSend)(data, sel("bytes"));
            unsigned long dataLen = ((unsigned long(*)(id,SEL))objc_msgSend)(data, sel("length"));
            write_file(fullPath, dataBytes, dataLen);
        }
    }

    // Cache check / compile / load
    id e = nullptr;
    bool loaded_from_cache = false;
    if (g_ane_persist_cache && file_exists(compiledMarker)) {
        e = nullptr;
        bool ok = ((bool(*)(id,SEL,unsigned int,id,id*))objc_msgSend)(
            mdl, sel("loadWithQoS:options:error:"), 21, ns_empty_dict(), &e);
        if (ok) {
            loaded_from_cache = true;
            g_ane_cache_load_count++;
        } else {
            remove(compiledMarker.c_str());
            e = nullptr;
        }
    }

    if (!loaded_from_cache) {
        e = nullptr;
        if (!((bool(*)(id,SEL,unsigned int,id,id*))objc_msgSend)(
                mdl, sel("compileWithQoS:options:error:"), 21, ns_empty_dict(), &e)) {
            fprintf(stderr, "ANE compile failed: %s\n",
                e ? to_cstr(((id(*)(id,SEL))objc_msgSend)(e, sel("description"))) : "unknown");
            remove(compiledMarker.c_str());
            ane_remove_compile_dir(td, true);
            objc_autoreleasePoolPop(local_pool);
            return nullptr;
        }
        e = nullptr;
        if (!((bool(*)(id,SEL,unsigned int,id,id*))objc_msgSend)(
                mdl, sel("loadWithQoS:options:error:"), 21, ns_empty_dict(), &e)) {
            fprintf(stderr, "ANE load failed: %s\n",
                e ? to_cstr(((id(*)(id,SEL))objc_msgSend)(e, sel("description"))) : "unknown");
            remove(compiledMarker.c_str());
            ane_remove_compile_dir(td, true);
            objc_autoreleasePoolPop(local_pool);
            return nullptr;
        }
        g_compile_count++;
        if (g_ane_persist_cache) {
            write_file(compiledMarker, "ok", 2);
        } else {
            remove(compiledMarker.c_str());
        }
    }

    // Create kernel struct
    ANEKernel* k = new ANEKernel();
    k->model = objc_retain_obj(mdl);
    k->tmpDir = td;
    k->nInputs = nInputs;
    k->nOutputs = nOutputs;
    k->inputBytes = (size_t*)malloc(nInputs * sizeof(size_t));
    k->outputBytes = (size_t*)malloc(nOutputs * sizeof(size_t));
    memcpy(k->inputBytes, inputSizes, nInputs * sizeof(size_t));
    memcpy(k->outputBytes, outputSizes, nOutputs * sizeof(size_t));

    // Create IOSurfaces
    k->ioInputs = (IOSurfaceRef*)malloc(nInputs * sizeof(IOSurfaceRef));
    k->ioOutputs = (IOSurfaceRef*)malloc(nOutputs * sizeof(IOSurfaceRef));
    for (int i = 0; i < nInputs; i++) {
        k->ioInputs[i] = ane_create_surface(inputSizes[i]);
        if (!k->ioInputs[i] || !ane_zero_surface(k->ioInputs[i])) {
            fprintf(stderr, "ANE: failed to init input IOSurface %d\n", i);
            delete k;
            objc_autoreleasePoolPop(local_pool);
            return nullptr;
        }
    }
    for (int i = 0; i < nOutputs; i++) {
        k->ioOutputs[i] = ane_create_surface(outputSizes[i]);
        if (!k->ioOutputs[i] || !ane_zero_surface(k->ioOutputs[i])) {
            fprintf(stderr, "ANE: failed to init output IOSurface %d\n", i);
            delete k;
            objc_autoreleasePoolPop(local_pool);
            return nullptr;
        }
    }

    // Create ANE request
    id wIns = ns_mutable_array(nInputs);
    id iIdx = ns_mutable_array(nInputs);
    for (int i = 0; i < nInputs; i++) {
        id ioObj = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
            g_ANEIO, sel("objectWithIOSurface:"), k->ioInputs[i]);
        ns_array_add(wIns, ioObj);
        ns_array_add(iIdx, ns_int(i));
    }
    id wOuts = ns_mutable_array(nOutputs);
    id oIdx = ns_mutable_array(nOutputs);
    for (int i = 0; i < nOutputs; i++) {
        id ioObj = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
            g_ANEIO, sel("objectWithIOSurface:"), k->ioOutputs[i]);
        ns_array_add(wOuts, ioObj);
        ns_array_add(oIdx, ns_int(i));
    }
    k->request = objc_retain_obj(
        ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
            g_ANEReq, sel("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            wIns, iIdx, wOuts, oIdx, (id)nullptr, (id)nullptr, ns_int(0)));

    objc_autoreleasePoolPop(local_pool);
    return k;
}

static bool ane_eval_raw(ANEKernel* k) {
    id e = nullptr;
    bool ok = ((bool(*)(id,SEL,unsigned int,id,id,id*))objc_msgSend)(
        k->model, sel("evaluateWithQoS:options:request:error:"),
        21, ns_empty_dict(), k->request, &e);
    for (int attempt = 0; !ok && attempt < 3; attempt++) {
        // macOS 27.3 occasionally aborts evals of freshly loaded
        // models (Code=47, underlying=0x15), deterministically for
        // some kernels on first use. Retry with a short pause; only
        // report if every retry also fails.
        usleep(100000);
        e = nullptr;
        ok = ((bool(*)(id,SEL,unsigned int,id,id,id*))objc_msgSend)(
            k->model, sel("evaluateWithQoS:options:request:error:"),
            21, ns_empty_dict(), k->request, &e);
    }
    if (!ok) {
        fprintf(stderr, "ANE eval failed: %s\n",
            e ? to_cstr(((id(*)(id,SEL))objc_msgSend)(e, sel("description"))) : "unknown");
    }
    return ok;
}

// ============ Public API implementations ============

#if defined(__aarch64__) || defined(__arm64__)
typedef __fp16 ane_fp16_t;
#define ANE_USE_NATIVE_FP16 1
#else
#define ANE_USE_NATIVE_FP16 0
#endif

bool ane_matvec(ANEKernel* k, float* output, const float* input, int in_dim, int out_dim) {
    if (k->kind == 1) {
        // FFN split: sub1 = fused gate+up (out 2*inter), CPU SiLU*mul,
        // sub2 = down matmul (inter -> dim).
        int inter = k->dim_b;
        if (!ane_matvec(k->sub1, k->scratch.data(), input, in_dim, 2 * inter))
            return false;
        float* hid = k->scratch.data() + 2 * inter;
        for (int i = 0; i < inter; i++) {
            float ga = k->scratch[i];
            hid[i] = ga / (1.0f + expf(-ga)) * k->scratch[inter + i];
        }
        return ane_matvec(k->sub2, output, hid, inter, out_dim);
    }
    if (k->kind == 2) {
        // fused_3 split: sub1 = fused a+b, sub2 = c matmul.
        if (!ane_matvec(k->sub1, output, input, in_dim, k->dim_a + k->dim_b))
            return false;
        return ane_matvec(k->sub2, output + k->dim_a + k->dim_b, input,
                          in_dim, k->dim_c);
    }
    const double pack_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;
    IOSurfaceRef in_surface = k->ioInputs[0];
    if (IOSurfaceLock(in_surface, 0, NULL) != kIOReturnSuccess) {
        fprintf(stderr, "ANE: IOSurfaceLock(input) failed\n");
        return false;
    }
    uint16_t* in_base = (uint16_t*)IOSurfaceGetBaseAddress(in_surface);
#if ANE_USE_NATIVE_FP16
    ane_fp16_t* in_base_h = (ane_fp16_t*)in_base;
#endif
#pragma clang loop vectorize(enable)
    for (int c = 0, idx = 0; c < in_dim; c++, idx += ANE_SPATIAL) {
#if ANE_USE_NATIVE_FP16
        in_base_h[idx] = (ane_fp16_t)input[c];
#else
        in_base[idx] = f32_to_f16(input[c]);
#endif
    }
    IOSurfaceUnlock(in_surface, 0, NULL);
    if (g_ane_stats_enabled) g_ane_stats.pack_ms += ane_now_ms() - pack_start;

    const double eval_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;
    const bool eval_ok = ane_eval_raw(k);
    if (g_ane_stats_enabled) {
        g_ane_stats.eval_count++;
        g_ane_stats.eval_ms += ane_now_ms() - eval_start;
    }
    if (!eval_ok) return false;

    const double unpack_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;

    IOSurfaceRef out_surface = k->ioOutputs[0];
    if (IOSurfaceLock(out_surface, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
        fprintf(stderr, "ANE: IOSurfaceLock(output) failed\n");
        return false;
    }
    const uint16_t* out_base = (const uint16_t*)IOSurfaceGetBaseAddress(out_surface);
#if ANE_USE_NATIVE_FP16
    const ane_fp16_t* out_base_h = (const ane_fp16_t*)out_base;
#endif
#pragma clang loop vectorize(enable)
    for (int c = 0, idx = 0; c < out_dim; c++, idx += ANE_SPATIAL) {
#if ANE_USE_NATIVE_FP16
        output[c] = (float)out_base_h[idx];
#else
        output[c] = f16_to_f32(out_base[idx]);
#endif
    }
    IOSurfaceUnlock(out_surface, kIOSurfaceLockReadOnly, NULL);
    if (g_ane_stats_enabled) g_ane_stats.unpack_ms += ane_now_ms() - unpack_start;

    return true;
}

bool ane_matbatch(ANEKernel* k, float* output, const float* input,
                  int in_dim, int out_dim, int batch) {
    if (batch <= 0 || batch > ANE_SPATIAL) return false;
    if (batch == 1) return ane_matvec(k, output, input, in_dim, out_dim);
    if (k->kind == 1) {
        int inter = k->dim_b;
        float* gu = k->scratch.data();
        float* hid = gu + 2 * (size_t)inter * ANE_SPATIAL;
        if (!ane_matbatch(k->sub1, gu, input, in_dim, 2 * inter, batch))
            return false;
        for (int s = 0; s < batch; s++) {
            const float* g = gu + (size_t)s * 2 * inter;
            float* h = hid + (size_t)s * inter;
            for (int i = 0; i < inter; i++) {
                float ga = g[i];
                h[i] = ga / (1.0f + expf(-ga)) * g[inter + i];
            }
        }
        return ane_matbatch(k->sub2, output, hid, inter, out_dim, batch);
    }
    if (k->kind != 0) return false;
    const double pack_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;
    IOSurfaceRef in_surface = k->ioInputs[0];
    if (IOSurfaceLock(in_surface, 0, NULL) != kIOReturnSuccess) return false;
    uint16_t* in_base = (uint16_t*)IOSurfaceGetBaseAddress(in_surface);
#if ANE_USE_NATIVE_FP16
    ane_fp16_t* in_base_h = (ane_fp16_t*)in_base;
#endif
    for (int c = 0; c < in_dim; c++) {
        for (int s = 0; s < batch; s++) {
#if ANE_USE_NATIVE_FP16
            in_base_h[c * ANE_SPATIAL + s] = (ane_fp16_t)input[(size_t)s * in_dim + c];
#else
            in_base[c * ANE_SPATIAL + s] = f32_to_f16(input[(size_t)s * in_dim + c]);
#endif
        }
    }
    IOSurfaceUnlock(in_surface, 0, NULL);
    if (g_ane_stats_enabled) g_ane_stats.pack_ms += ane_now_ms() - pack_start;

    const double eval_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;
    const bool eval_ok = ane_eval_raw(k);
    if (g_ane_stats_enabled) {
        g_ane_stats.eval_count++;
        g_ane_stats.eval_ms += ane_now_ms() - eval_start;
    }
    if (!eval_ok) return false;

    const double unpack_start = g_ane_stats_enabled ? ane_now_ms() : 0.0;
    IOSurfaceRef out_surface = k->ioOutputs[0];
    if (IOSurfaceLock(out_surface, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess)
        return false;
    const uint16_t* out_base = (const uint16_t*)IOSurfaceGetBaseAddress(out_surface);
#if ANE_USE_NATIVE_FP16
    const ane_fp16_t* out_base_h = (const ane_fp16_t*)out_base;
#endif
    for (int c = 0; c < out_dim; c++) {
        for (int s = 0; s < batch; s++) {
#if ANE_USE_NATIVE_FP16
            output[(size_t)s * out_dim + c] = (float)out_base_h[c * ANE_SPATIAL + s];
#else
            output[(size_t)s * out_dim + c] = f16_to_f32(out_base[c * ANE_SPATIAL + s]);
#endif
        }
    }
    IOSurfaceUnlock(out_surface, kIOSurfaceLockReadOnly, NULL);
    if (g_ane_stats_enabled) g_ane_stats.unpack_ms += ane_now_ms() - unpack_start;
    return true;
}

void ane_free(ANEKernel* k) {
    if (!k) return;
    if (k->kind != 0) {
        ane_free(k->sub1);
        ane_free(k->sub2);
        delete k;
        return;
    }
    id e = nullptr;
    ((bool(*)(id,SEL,unsigned int,id*))objc_msgSend)(
        k->model, sel("unloadWithQoS:error:"), 21, &e);
    for (int i = 0; i < k->nInputs; i++) CFRelease(k->ioInputs[i]);
    for (int i = 0; i < k->nOutputs; i++) CFRelease(k->ioOutputs[i]);
    if (!g_ane_persist_cache) {
        remove_dir(k->tmpDir);
    }
    free(k->ioInputs); free(k->ioOutputs);
    free(k->inputBytes); free(k->outputBytes);
    objc_release_obj(k->request);
    objc_release_obj(k->model);
    delete k;
}

void ane_free_layer(LayerANEKernels* lk) {
    ane_free(lk->first_proj);
    ane_free(lk->o_proj);
    ane_free(lk->fused_ffn);
    lk->first_proj = lk->o_proj = lk->fused_ffn = nullptr;
}

// ============ High-level compile functions ============

ANEKernel* ane_compile_matmul(const uint16_t* bf16_weights, int out_dim, int in_dim) {
    void* pool = objc_autoreleasePoolPush();
    id wdict = build_weight_dict_1(bf16_weights, out_dim * in_dim, "weight");
    id mil = mil_gen_matmul(out_dim, in_dim);
    size_t in_bytes = (size_t)in_dim * SP * sizeof(uint16_t);
    size_t out_bytes = (size_t)out_dim * SP * sizeof(uint16_t);
    ANEKernel* r = ane_compile_raw(mil, wdict, 1, &in_bytes, 1, &out_bytes);
    objc_autoreleasePoolPop(pool);
    return r;
}

// Fused projections are compiled as a single matmul over row-concatenated
// weights: one weight blob and one ANE model instead of a multi-blob
// graph. Besides avoiding the macOS 27.3 multi-blob compile failure,
// this halves the number of loaded ANE models, which matters because
// evals start aborting (Code=47) once ~145 models are resident.
static ANEKernel* compile_concat_matmul(
    const uint16_t* const* parts, const int* part_outs, int n_parts, int in_dim) {
    int total_out = 0;
    for (int i = 0; i < n_parts; i++) total_out += part_outs[i];
    std::vector<uint16_t> cat((size_t)total_out * in_dim);
    size_t off = 0;
    for (int i = 0; i < n_parts; i++) {
        size_t n = (size_t)part_outs[i] * in_dim;
        memcpy(cat.data() + off, parts[i], n * sizeof(uint16_t));
        off += n;
    }
    return ane_compile_matmul(cat.data(), total_out, in_dim);
}

ANEKernel* ane_compile_fused_2(const uint16_t* bf16_a, int a_out,
                                const uint16_t* bf16_b, int b_out,
                                int in_dim) {
    const uint16_t* parts[2] = {bf16_a, bf16_b};
    const int outs[2] = {a_out, b_out};
    return compile_concat_matmul(parts, outs, 2, in_dim);
}

// macOS 27.3's ANE compiler rejects bundles containing 3 weight files
// when the weights are incompressible ("verifyBundleAtPath: invalid
// model"); 1-2 weight files compile fine, and constant weights pass
// only because they compress. Graphs that used 3 blobs (fused_3 QKV,
// fused_ffn) are therefore split into <=2-blob sub-kernels behind the
// same ANEKernel handle: FFN becomes fused gate+up, CPU SiLU*mul, down
// matmul; fused_3 becomes fused a+b plus a c matmul. This costs one
// extra ANE eval per FFN/QKV but keeps the model code unchanged.
static ANEKernel* make_composite(int kind, ANEKernel* sub1, ANEKernel* sub2,
                                 int dim_a, int dim_b, int dim_c) {
    if (!sub1 || !sub2) {
        ane_free(sub1);
        ane_free(sub2);
        return nullptr;
    }
    ANEKernel* k = new ANEKernel();
    k->model = nullptr;
    k->ioInputs = nullptr;
    k->ioOutputs = nullptr;
    k->request = nullptr;
    k->nInputs = 0;
    k->nOutputs = 0;
    k->inputBytes = nullptr;
    k->outputBytes = nullptr;
    k->kind = kind;
    k->sub1 = sub1;
    k->sub2 = sub2;
    k->dim_a = dim_a;
    k->dim_b = dim_b;
    k->dim_c = dim_c;
    if (kind == 1) k->scratch.resize(3 * (size_t)dim_b * ANE_SPATIAL);
    return k;
}

ANEKernel* ane_compile_fused_3(const uint16_t* bf16_a, int a_out,
                                const uint16_t* bf16_b, int b_out,
                                const uint16_t* bf16_c, int c_out,
                                int in_dim) {
    const uint16_t* parts[3] = {bf16_a, bf16_b, bf16_c};
    const int outs[3] = {a_out, b_out, c_out};
    return compile_concat_matmul(parts, outs, 3, in_dim);
}

ANEKernel* ane_compile_fused_ffn(const uint16_t* gate_bf16, const uint16_t* up_bf16,
                                  const uint16_t* down_bf16, int dim, int inter_ch) {
    ANEKernel* gu = ane_compile_fused_2(gate_bf16, inter_ch, up_bf16, inter_ch, dim);
    ANEKernel* down = ane_compile_matmul(down_bf16, dim, inter_ch);
    return make_composite(1, gu, down, dim, inter_ch, 0);
}

// ============ Blob file loading ============

static id load_blob_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "ANE: cannot open blob %s\n", path.c_str());
        return (id)nullptr;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc(len);
    fread(buf, 1, len, f);
    fclose(f);
    return ns_data_nocopy(buf, len);
}

static id blob_weight_dict_1(const std::string& path, const char* name) {
    id blob = load_blob_file(path);
    if (!blob) return (id)nullptr;
    char kbuf[128]; snprintf(kbuf, sizeof(kbuf), "@model_path/weights/%s.bin", name);
    id k = ns_str(kbuf); id v = ns_weight_entry(blob);
    return ns_dict(&k, &v, 1);
}

static id blob_weight_dict_2(const std::string& a_path, const char* name_a,
                              const std::string& b_path, const char* name_b) {
    id ba = load_blob_file(a_path);
    id bb = load_blob_file(b_path);
    if (!ba || !bb) return (id)nullptr;
    char ka[128], kb[128];
    snprintf(ka, sizeof(ka), "@model_path/weights/%s.bin", name_a);
    snprintf(kb, sizeof(kb), "@model_path/weights/%s.bin", name_b);
    id keys[]   = { ns_str(ka), ns_str(kb) };
    id values[] = { ns_weight_entry(ba), ns_weight_entry(bb) };
    return ns_dict(keys, values, 2);
}

[[maybe_unused]] static id blob_weight_dict_3(const std::string& a_path, const char* name_a,
                              const std::string& b_path, const char* name_b,
                              const std::string& c_path, const char* name_c) {
    id ba = load_blob_file(a_path);
    id bb = load_blob_file(b_path);
    id bc = load_blob_file(c_path);
    if (!ba || !bb || !bc) return (id)nullptr;
    char ka[128], kb[128], kc[128];
    snprintf(ka, sizeof(ka), "@model_path/weights/%s.bin", name_a);
    snprintf(kb, sizeof(kb), "@model_path/weights/%s.bin", name_b);
    snprintf(kc, sizeof(kc), "@model_path/weights/%s.bin", name_c);
    id keys[]   = { ns_str(ka), ns_str(kb), ns_str(kc) };
    id values[] = { ns_weight_entry(ba), ns_weight_entry(bb), ns_weight_entry(bc) };
    return ns_dict(keys, values, 3);
}

// ============ High-level compile from blob files ============

ANEKernel* ane_compile_matmul_blob(const std::string& blob_path, int out_dim, int in_dim) {
    void* pool = objc_autoreleasePoolPush();
    id wdict = blob_weight_dict_1(blob_path, "weight");
    if (!wdict) { objc_autoreleasePoolPop(pool); return nullptr; }
    id mil = mil_gen_matmul(out_dim, in_dim);
    size_t in_bytes = (size_t)in_dim * SP * sizeof(uint16_t);
    size_t out_bytes = (size_t)out_dim * SP * sizeof(uint16_t);
    ANEKernel* r = ane_compile_raw(mil, wdict, 1, &in_bytes, 1, &out_bytes);
    objc_autoreleasePoolPop(pool);
    return r;
}

// Blob-file variant of compile_concat_matmul: pre-converted blobs hold
// fp16 data after a 128-byte header; concatenate the data sections into
// a single new blob.
static ANEKernel* compile_concat_matmul_blob(
    const std::string* paths, const int* part_outs, int n_parts, int in_dim) {
    void* pool = objc_autoreleasePoolPush();
    int total_out = 0;
    for (int i = 0; i < n_parts; i++) total_out += part_outs[i];
    size_t wsize = (size_t)total_out * in_dim * 2;
    uint8_t* buf = (uint8_t*)calloc(128 + wsize, 1);
    buf[0] = 0x01; buf[4] = 0x02;
    uint8_t* chunk = buf + 64;
    chunk[0] = 0xEF; chunk[1] = 0xBE; chunk[2] = 0xAD; chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *(uint32_t*)(chunk + 8) = (uint32_t)wsize;
    *(uint32_t*)(chunk + 16) = 128;
    size_t off = 128;
    for (int i = 0; i < n_parts; i++) {
        id blob = load_blob_file(paths[i]);
        size_t need = (size_t)part_outs[i] * in_dim * 2;
        unsigned long len = blob
            ? ((unsigned long(*)(id,SEL))objc_msgSend)(blob, sel("length")) : 0;
        if (!blob || len < 128 + need) {
            free(buf);
            objc_autoreleasePoolPop(pool);
            return nullptr;
        }
        memcpy(buf + off,
               (const uint8_t*)((const void*(*)(id,SEL))objc_msgSend)(blob, sel("bytes")) + 128,
               need);
        off += need;
    }
    id k = ns_str("@model_path/weights/weight.bin");
    id v = ns_weight_entry(ns_data_nocopy(buf, 128 + wsize));
    id wdict = ns_dict(&k, &v, 1);
    id mil = mil_gen_matmul(total_out, in_dim);
    size_t in_bytes = (size_t)in_dim * SP * sizeof(uint16_t);
    size_t out_bytes = (size_t)total_out * SP * sizeof(uint16_t);
    ANEKernel* r = ane_compile_raw(mil, wdict, 1, &in_bytes, 1, &out_bytes);
    objc_autoreleasePoolPop(pool);
    return r;
}

ANEKernel* ane_compile_fused_2_blob(const std::string& a_path, int a_out,
                                     const std::string& b_path, int b_out,
                                     int in_dim) {
    const std::string paths[2] = {a_path, b_path};
    const int outs[2] = {a_out, b_out};
    return compile_concat_matmul_blob(paths, outs, 2, in_dim);
}

ANEKernel* ane_compile_fused_3_blob(const std::string& a_path, int a_out,
                                     const std::string& b_path, int b_out,
                                     const std::string& c_path, int c_out,
                                     int in_dim) {
    const std::string paths[3] = {a_path, b_path, c_path};
    const int outs[3] = {a_out, b_out, c_out};
    return compile_concat_matmul_blob(paths, outs, 3, in_dim);
}

ANEKernel* ane_compile_fused_ffn_blob(const std::string& gate_path, const std::string& up_path,
                                       const std::string& down_path, int dim, int inter_ch) {
    ANEKernel* gu = ane_compile_fused_2_blob(gate_path, inter_ch, up_path, inter_ch, dim);
    ANEKernel* down = ane_compile_matmul_blob(down_path, dim, inter_ch);
    return make_composite(1, gu, down, dim, inter_ch, 0);
}

} // namespace ane_lm
