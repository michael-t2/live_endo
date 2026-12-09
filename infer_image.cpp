// infer_image.cpp
//
// Reads a CSV of 100 float64 images (64x64 each) from the program's folder,
// picks one image, normalises it to 0-1, runs it through model.onnx using
// libonnx_wrapper.dll, and saves the model's output as a greyscale PNG.
//
// PNG writing uses stb_image_write.h (public domain, single header,
// https://github.com/nothings/stb), which must sit next to this file.
//
// Build on macOS (cross-compile for 64-bit Windows):
//   x86_64-w64-mingw32-g++ -O2 -std=c++17 -static -o infer_image.exe infer_image.cpp ./libonnx_wrapper.dll
//
// Usage:   infer_image.exe [csv file] [image index] [model file] [output png]
// Defaults:                 rest.csv   0             model.onnx   output.png
// Relative paths are resolved against the folder the .exe is in.
//
// At run time these must sit next to infer_image.exe:
//   libonnx_wrapper.dll, onnxruntime.dll, onnxruntime_providers_shared.dll,
//   model.onnx and the CSV file.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif


// ----------------------------------------------------------------------------
// Functions exported by libonnx_wrapper.dll (see wrapper.h / wrapper.cpp).
// They are plain C functions, so we declare them with extern "C" and link
// against the DLL directly.
// ----------------------------------------------------------------------------
extern "C" {
int     CreateSession(const char* modelPath);
int     DestroySession(int sessionId);
int     GetInputCount(int sessionId);
int     GetOutputCount(int sessionId);
int     GetInputShapeDimCount(int sessionId, int inputIndex);
int64_t GetInputShapeDim(int sessionId, int inputIndex, int dimIndex);
int     GetOutputShapeDimCount(int sessionId, int outputIndex);
int64_t GetOutputShapeDim(int sessionId, int outputIndex, int dimIndex);
int     RunInference(int sessionId, int inputIndex, float* inputBuffer, int inputSize,
                     int outputIndex, float* outputBuffer, int outputSize);
int     GetLastErrorMessage(int sessionId, char* buffer, int bufferSize);
}

// ----------------------------------------------------------------------------
// Dataset dimensions: 100 images, each 64 x 64 pixels.
// ----------------------------------------------------------------------------
constexpr int NUM_IMAGES = 100;
constexpr int IMG_H      = 64;
constexpr int IMG_W      = 64;
constexpr int IMG_PIXELS = IMG_H * IMG_W;   // 4096 values per image

// The whole dataset as a 100 x 64 x 64 array of float64 values.
// (static so the ~3 MB array lives in global memory, not on the stack)
static double images[NUM_IMAGES][IMG_H][IMG_W];

static std::string ExeDirectory(const char* argv0) {

    std::string path(argv0);
    // Keep everything up to and including the last path separator.
    size_t slash = path.find_last_of("\\/");
    return (slash == std::string::npos) ? std::string("./") : path.substr(0, slash + 1);
}

// Join a file name onto the exe folder unless it is already an absolute path.
static std::string ResolvePath(const std::string& dir, const std::string& name) {
    bool absolute = (!name.empty() && (name[0] == '/' || name[0] == '\\')) ||
                    (name.size() > 1 && name[1] == ':');   // e.g. C:\...
    return absolute ? name : dir + name;
}

// ============================================================================
// Helper: read the CSV into images[100][64][64].
// Values may be separated by commas, tabs, semicolons, spaces or newlines.
// They are read in order, so it works for one image per row (100 rows of
// 4096 values) or one image row per line (6400 rows of 64 values).
// "NaN" entries are kept as NaN and dealt with during normalisation.
// ============================================================================
static bool LoadCsv(const std::string& path) {
    // Read the whole file into memory.
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "Could not open CSV file: %s\n", path.c_str());
        return false;
    }
    std::string text;
    char chunk[65536];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) text.append(chunk, n);
    fclose(f);

    // Walk through the text, converting each value with strtod
    // (which also understands "NaN"), and store it in the 3D array.
    const char* p   = text.c_str();
    const char* end = p + text.size();
    size_t count = 0;
    const size_t total = (size_t)NUM_IMAGES * IMG_PIXELS;

    while (p < end && count < total) {
        // Skip separators between values.
        while (p < end && strchr(",;\t \r\n", *p) && *p != '\0') p++;
        if (p >= end) break;

        char* next = nullptr;
        double value = strtod(p, &next);
        if (next == p) {
            fprintf(stderr, "CSV parse error near value #%zu\n", count + 1);
            return false;
        }
        p = next;

        // Flat index -> [image][row][column]
        size_t img = count / IMG_PIXELS;
        size_t row = (count % IMG_PIXELS) / IMG_W;
        size_t col = count % IMG_W;
        images[img][row][col] = value;
        count++;
    }

    if (count != total) {
        fprintf(stderr, "CSV has %zu values, expected %zu (100 x 64 x 64)\n", count, total);
        return false;
    }
    return true;
}

// Print the wrapper's stored error message for a session.
static void PrintWrapperError(int sessionId, const char* what) {
    char msg[1024];
    GetLastErrorMessage(sessionId, msg, sizeof(msg));
    fprintf(stderr, "%s failed: %s\n", what, msg);
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char** argv) {
    // ------------------------------------------------------------------
    // Step 1: Work out the file names (command-line arguments or defaults)
    //         and resolve them relative to the folder of this program.
    // ------------------------------------------------------------------
    const std::string dir       = ExeDirectory(argv[0]);
    const std::string csvPath   = ResolvePath(dir, argc > 1 ? argv[1] : "rest.csv");
    const int         imageIdx  = argc > 2 ? atoi(argv[2]) : 0;
    const std::string modelPath = ResolvePath(dir, argc > 3 ? argv[3] : "model.onnx");
    const std::string pngPath   = ResolvePath(dir, argc > 4 ? argv[4] : "output.png");

    if (imageIdx < 0 || imageIdx >= NUM_IMAGES) {
        fprintf(stderr, "Image index must be between 0 and %d\n", NUM_IMAGES - 1);
        return 1;
    }

    // ------------------------------------------------------------------
    // Step 2: Read the CSV into the 100 x 64 x 64 float64 array.
    // ------------------------------------------------------------------
    printf("Reading %s ...\n", csvPath.c_str());
    if (!LoadCsv(csvPath)) return 1;

    // ------------------------------------------------------------------
    // Step 3: Pick one 64 x 64 image and find its minimum and maximum,
    //         ignoring NaN pixels (they have no measured value).
    // ------------------------------------------------------------------
    double (*img)[IMG_W] = images[imageIdx];
    double minVal = INFINITY, maxVal = -INFINITY;
    int nanCount = 0;
    for (int y = 0; y < IMG_H; y++) {
        for (int x = 0; x < IMG_W; x++) {
            double v = img[y][x];
            if (std::isnan(v)) { nanCount++; continue; }
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }
    }
    if (nanCount == IMG_PIXELS) {
        fprintf(stderr, "Image %d contains only NaN values\n", imageIdx);
        return 1;
    }
    printf("Image %d: min %.4f, max %.4f, %d NaN pixels\n", imageIdx, minVal, maxVal, nanCount);

    // ------------------------------------------------------------------
    // Step 4: Normalise to 0-1 with (value - min) / (max - min)  
    //         NaN pixels are set to 0. If every pixel is equal, all are 0.
    // ------------------------------------------------------------------
    std::vector<double> input(IMG_PIXELS);
    const double range = maxVal - minVal;
    for (int y = 0; y < IMG_H; y++) {
        for (int x = 0; x < IMG_W; x++) {
            double v = img[y][x];
            double norm = (std::isnan(v) || range == 0.0) ? 0.0 : (v - minVal) / range;
            input[(size_t)y * IMG_W + x] = norm;
        }
    }

    // ------------------------------------------------------------------
    // Step 5: Load the ONNX model through the wrapper DLL.
    //         CreateSession returns a session ID (>= 1) or -1 on failure.
    // ------------------------------------------------------------------
    printf("Loading model %s ...\n", modelPath.c_str());
    int session = CreateSession(modelPath.c_str());
    if (session < 0) {
        // The session is discarded on failure, so the wrapper's message
        // has already been printed to stderr by the DLL.
        fprintf(stderr, "CreateSession failed\n");
        return 1;
    }

    // ------------------------------------------------------------------
    // Step 6: Check the model's input and output sizes match one
    //         64 x 64 image (the model here is [1, 1, 64, 64] for both).
    //         A dynamic dimension (-1) is treated as 1.
    // ------------------------------------------------------------------
    int64_t inElems = 1, outElems = 1;
    for (int d = 0; d < GetInputShapeDimCount(session, 0); d++) {
        int64_t dim = GetInputShapeDim(session, 0, d);
        inElems *= (dim > 0 ? dim : 1);
    }
    for (int d = 0; d < GetOutputShapeDimCount(session, 0); d++) {
        int64_t dim = GetOutputShapeDim(session, 0, d);
        outElems *= (dim > 0 ? dim : 1);
    }
    if (GetInputCount(session) < 1 || GetOutputCount(session) < 1 ||
        inElems != IMG_PIXELS || outElems != IMG_PIXELS) {
        fprintf(stderr, "Model expects %lld input / %lld output values, not %d\n",
                (long long)inElems, (long long)outElems, IMG_PIXELS);
        DestroySession(session);
        return 1;
    }

    // ------------------------------------------------------------------
    // Step 7: Run inference on the single normalised image.
    //         Input 0 -> output 0, 4096 floats each way.
    // ------------------------------------------------------------------
    std::vector<float> output(IMG_PIXELS);
    if (RunInference(session, 0, input.data(), IMG_PIXELS,
                     0, output.data(), IMG_PIXELS) != 0) {
        PrintWrapperError(session, "RunInference");
        DestroySession(session);
        return 1;
    }

    // ------------------------------------------------------------------
    // Step 8: Release the model; we have the result in `output`.
    // ------------------------------------------------------------------
    DestroySession(session);

    // ------------------------------------------------------------------
    // Step 9: Convert the model output (expected range 0-1) to 0-255
    //         greyscale bytes. Values outside 0-1 are clamped so they
    //         don't wrap around when cast to uint8_t; NaN becomes 0.
    // ------------------------------------------------------------------

    std::vector<uint8_t> pixels(IMG_PIXELS);
    const float outRange = 1;
    for (int i = 0; i < IMG_PIXELS; i++) {
        float v = output[i];
        float scaled = (std::isnan(v) || !(outRange > 0.0f)) ? 0.0f : (v) / outRange;
        scaled = std::clamp(scaled, 0.0f, 1.0f);
        pixels[i] = (uint8_t)std::lround(scaled * 255.0f);
    }


    // ------------------------------------------------------------------
    // Step 10: Write the raw model output to "output.dat" for NumPy.
    //          The 4096 float32 values (64 x 64, row-major, unscaled)
    //          are written exactly as they are in memory: no header and
    //          no byte-order conversion (the machine's native order,
    //          little-endian on x86-64 Windows). Opened in binary mode
    //          ("wb") so Windows doesn't alter any bytes.
    // ------------------------------------------------------------------
    const std::string datPath = ResolvePath(dir, "output.dat");
    FILE* dat = fopen(datPath.c_str(), "wb");
    if (!dat) {
        fprintf(stderr, "Could not create binary file: %s\n", datPath.c_str());
        return 1;
    }
    size_t written = fwrite(output.data(), sizeof(float), output.size(), dat);
    fclose(dat);
    if (written != output.size()) {
        fprintf(stderr, "Could not write all data to %s\n", datPath.c_str());
        return 1;
    }
    printf("Saved %s (%zu float32 values, %zu bytes)\n",
           datPath.c_str(), written, written * sizeof(float));
    return 0;
}
