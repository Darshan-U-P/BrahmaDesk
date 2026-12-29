#include "core/native/packed_dot.hpp"
#include <iostream>
#include <random>
int main() {
    using namespace bhrama;
    std::mt19937 rng(11);
    {
        std::mt19937 gen(267);
        std::vector<float> scratch;
        for (int n : {256, 768, 2048, 4096}) {
            std::vector<BlockQ4_K> blocks(n/256);
            std::vector<float> x(n);
            for (int trial=0; trial<64; ++trial) {
                for (auto& b : blocks) {
                    b.d = 0x2400 + gen()%1024;
                    b.dmin = 0x2000 + gen()%1024;
                    for (auto& v : b.qs) v=uint8_t(gen());
                    for (auto& v : b.scales) v=uint8_t(gen());
                }
                for (auto& v : x) v=(int(gen()%20001)-10000)/317.0f;
                const auto* sums=prepare_q4_sums(scratch,x.data(),n);
                if (!sums) continue; // Scalar builds retain the ordinary dot.
                const float a=vec_dot_row(blocks.data(),GGMLType::Q4_K,x.data(),n);
                const float b=vec_dot_row<true>(blocks.data(),GGMLType::Q4_K,x.data(),n,sums);
                if (a!=b) { std::cerr<<"Q4_K lane sums mismatch"; return 1; }
            }
        }
    }
    for (int trial=0; trial<32; ++trial) {
        uint8_t bytes[1+22*3];
        for(auto& b:bytes)b=uint8_t(rng());
        auto data=bytes+1;
        float weights[96],x[96],expected=0;
        for(int i=0;i<3;++i)data[22*i+1]=uint8_t(0x24 | ((trial&1)<<7));
        dequantize_row(data,GGMLType::Q5_0,weights,96);
        auto half=[](const uint8_t *b){return fp16_to_fp32(b[0]|(b[1]<<8));};
        for(int i=0;i<96;++i) {
            float ref=quant::element(6,data+22*(i/32),i%32,half);
            if(weights[i]!=ref)return 5;
            x[i]=float(int(rng()%17)-8)/8;
            expected+=ref*x[i];
        }
        if(vec_dot_row(data,GGMLType::Q5_0,x,96)!=expected)return 6;
    }
    for(int trial=0;trial<32;++trial){
        std::vector<uint8_t> raw(1+3*210);
        for(auto &x:raw)x=uint8_t(rng());
        auto data=raw.data()+1;
        std::vector<float> weights(768),x(768*9);
        for(auto &v:x)v=float(int(rng()%101)-50)/50;
        for(int i=0;i<3;++i) {
            data[176*i+1]=0x23; data[176*i+3]=0x22;
        }
        dequantize_row(data,GGMLType::Q5_K,weights.data(),768);
        auto half=[](const uint8_t *b){return fp16_to_fp32(b[0]|(b[1]<<8));};
        for(int i=0;i<768;++i)
            if(weights[i]!=quant::element(13,data+176*(i/256),i%256,half))return 2;
        float out[18]={};
        native::batch_dot(weights.data(),x.data(),768,9,out,2);
        for(int j=0;j<9;++j)
            if(out[2*j]!=vec_dot_row(weights.data(),GGMLType::F32,x.data()+768*j,768)||out[2*j+1]!=0)return 3;
        for(int i=0;i<3;++i)data[210*i+209]=0x19;
        dequantize_row(data,GGMLType::Q6_K,weights.data(),768);
        double expected=0;
        for(int i=0;i<768;++i)expected+=double(weights[i])*x[i];
        if(std::abs(expected-vec_dot_row(data,GGMLType::Q6_K,x.data(),768))>1e-3*(1+std::abs(expected)))return 4;
    }
    for (auto type : {GGMLType::Q2_K, GGMLType::Q3_K}) {
        int stride = int(ggml_type_bytes(type));
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint8_t> bytes(stride * 3);
            for (auto &b : bytes)
                b = uint8_t(rng());
            for (int i = 0; i < 3; i++) {
                auto p = bytes.data() + i * stride;
                if (type == GGMLType::Q2_K) {
                    p[81] = 0x19;
                    p[83] = 0x18;
                } else
                    p[109] = 0x12;
            }
            std::vector<float> x(768);
            for (auto &v : x)
                v = float(int(rng() % 101) - 50) / 41;
            auto ref = vec_dot_row(bytes.data(), type, x.data(), 768);
            auto got = native::dot(bytes.data(), type, x.data(), 768);
            if (!std::isfinite(got) || std::abs(got - ref) > 1e-5f) {
                std::cerr << ref << " vs " << got;
                return 1;
            }
        }
    }
}
