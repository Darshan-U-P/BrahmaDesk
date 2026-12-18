#pragma once
#include "tensors.hpp"
#ifdef _WIN32
#include <wincodec.h>
#include <wrl/client.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif
namespace bhrama::native {
inline V rgb(const S &path, int edge) {
#ifdef _WIN32
    using Microsoft::WRL::ComPtr;
    struct Com {
        HRESULT h = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Com() {
            if (SUCCEEDED(h))
                CoUninitialize();
        }
    } com;
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICBitmapScaler> scaler;
    ComPtr<IWICFormatConverter> fmt;
    UINT w = 0, h = 0;
    std::vector<BYTE> pixels(edge * edge * 3);
    check(SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                     IID_PPV_ARGS(&factory))) &&
              SUCCEEDED(factory->CreateDecoderFromFilename(std::filesystem::path(path).c_str(), nullptr,
                                                           GENERIC_READ, WICDecodeMetadataCacheOnDemand,
                                                           &decoder)) &&
              SUCCEEDED(decoder->GetFrame(0, &frame)) && SUCCEEDED(frame->GetSize(&w, &h)) && w && h &&
              uint64_t(w) * h <= 64000000 && SUCCEEDED(factory->CreateBitmapScaler(&scaler)) &&
              SUCCEEDED(scaler->Initialize(frame.Get(), edge, edge, WICBitmapInterpolationModeFant)) &&
              SUCCEEDED(factory->CreateFormatConverter(&fmt)) &&
              SUCCEEDED(fmt->Initialize(scaler.Get(), GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                                        nullptr, 0, WICBitmapPaletteTypeCustom)) &&
              SUCCEEDED(fmt->CopyPixels(nullptr, edge * 3, UINT(pixels.size()), pixels.data())),
          "cannot decode image (64 megapixel limit)");
    V result;
    result.reserve(pixels.size());
    for (auto c : pixels)
        result.push_back(c / 127.5f - 1);
    return result;
#else
    throw std::runtime_error("Image decoding requires Windows WIC");
#endif
}
// SmolVLM 256M: one square SigLIP view, pixel shuffle and modality projection.
inline V vision(Weights &a, const S &image) {
    constexpr int d = 768, n = 1024, head = 64;
    auto project = a.file.meta("clip.projector_type");
    check(a.arch == "clip" && project && project->str == "idefics3" && a.number("vision.image_size") == 512 &&
              a.number("vision.patch_size") == 16 && a.number("vision.block_count") == 12 &&
              a.number("vision.projector.scale_factor") == 4,
          "expected SmolVLM-256M projector");
    auto rgbData = rgb(image, 512);
    auto &patch = a.get("v.patch_embd.weight");
    check(patch.dims[0] == 16 && patch.dims[1] == 16 && patch.dims[2] == 3 && patch.dims[3] == d &&
              patch.type == GGMLType::F32,
          "invalid patch weights");
    auto bias = a.row("v.patch_embd.bias");
    auto &pos = a.get("v.position_embd.weight");
    check(bias.size() == d && pos.ne0() == d && pos.ne1() == n && pos.type == GGMLType::F32,
          "invalid patch embeddings");
    V x(n * d);
    a.pool.parallel_for(n, [&](auto start, auto end) {
        for (int i = int(start); i < end; i++) {
            float px[d];
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 16; y++)
                    for (int z = 0; z < 16; z++)
                        px[c * 256 + y * 16 + z] =
                            rgbData[3 * ((i / 32 * 16 + y) * 512 + i % 32 * 16 + z) + c];
            for (int j = 0; j < d; j++)
                x[i * d + j] = bias[j] + static_cast<const float *>(pos.row_ptr(i))[j] +
                               vec_dot_row(patch.row_ptr(j * 48), patch.type, px, d);
        }
    });
    float eps = a.real("vision.attention.layer_norm_epsilon", 1e-6f);
    for (int l = 0; l < 12; ++l) {
        S p = "v.blk." + std::to_string(l) + ".";
        auto y = a.norm(p + "ln1", x, eps, true);
        auto q = a.linear(p + "attn_q", y, n), k = a.linear(p + "attn_k", y, n),
             v = a.linear(p + "attn_v", y, n);
        check(q.size() == x.size() && k.size() == x.size() && v.size() == x.size(), "invalid vision heads");
        V z(n * d);
        a.pool.parallel_for(n, [&](auto start, auto end) {
            V score(n);
            for (int i = int(start); i < end; ++i)
                for (int j = 0; j < d; j += head) {
                    for (int t = 0; t < n; ++t)
                        score[t] =
                            vec_dot_row(k.data() + t * d + j, GGMLType::F32, q.data() + i * d + j, head) / 8;
                    float hi = *std::max_element(score.begin(), score.end()), sum = 0;
                    for (auto &s : score)
                        sum += s = std::exp(s - hi);
                    auto out = z.data() + i * d + j;
                    for (int t = 0; t < n; t++) {
                        float prob = score[t] / sum;
                        for (int r = 0; r < head; r++)
                            out[r] += prob * v[t * d + j + r];
                    }
                }
        });
        add(x, a.linear(p + "attn_out", z, n));
        y = a.linear(p + "ffn_down", a.norm(p + "ln2", x, eps, true), n);
        for (auto &f : y)
            f = gelu(f);
        add(x, a.linear(p + "ffn_up", y, n));
    }
    x = a.norm("v.post_ln", std::move(x), eps, true);
    V packed;
    packed.reserve(x.size());
    for (int y = 0; y < 32; y += 4)
        for (int i = 0; i < 32; i += 4)
            for (int r = 0; r < 4; r++) {
                auto first = x.begin() + ((y + r) * 32 + i) * d;
                packed.insert(packed.end(), first, first + 4 * d);
            }
    return a.linear("mm.model.fc", packed, 64);
}
} // namespace bhrama::native
