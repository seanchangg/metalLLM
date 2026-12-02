//Parity dump for parity/parity_torch.py. Compiled only with -DPARITY_DUMP=ON,
//so the benchmark builds do not contain it. It writes what the GPU computed
//to PARITY_DIR (default "parity_out") as raw little-endian files:
//  meta.json            dims, flat layout, hyperparameters
//  master_0000.f32      the fp32 master weights before the first step
//  batches.u32          per step: BLOCK_SIZE inputs, then BLOCK_SIZE targets
//  loss.f32             per step: the BLOCK_SIZE per-row losses
//  grad_NNNN.bf16       per step: the flat gradient buffer MetalStep read
//  master_NNNN.f32, m_NNNN.bf16, v_NNNN.bf16   at steps 1, 10, 100
//
//Depends on Model, so include this AFTER model.h.
#pragma once

struct ParityDump {
    Model& model;
    std::string dir;
    std::ofstream batchFile;
    std::ofstream lossFile;

    explicit ParityDump(Model& m) : model(m) {
        const char* env = std::getenv("PARITY_DIR");
        dir = env ? env : "parity_out";
        batchFile.open(dir + "/batches.u32", std::ios::binary);
        lossFile.open(dir + "/loss.f32", std::ios::binary);
        if (!batchFile || !lossFile) {
            throw std::runtime_error("parity dump: cannot write to " + dir + " (create the directory first)");
        }
        writeMeta();
        writeBuffer("master", 0, model.parameterBuffer, model.optCount * sizeof(float), "f32");
    }

    void writeBuffer(const char* name, int step, MTL::Buffer* buffer, size_t bytes, const char* ext) {
        char path[32];
        std::snprintf(path, sizeof(path), "/%s_%04d.%s", name, step, ext);
        std::ofstream out(dir + path, std::ios::binary);
        out.write(static_cast<const char*>(buffer->contents()), (std::streamsize)bytes);
    }

    //the flat layout is the registration order in Model's constructor
    void writeMeta() {
        std::ofstream out(dir + "/meta.json");
        out << "{\n  \"block_size\": " << model.blockSize << ",\n  \"vocab_size\": " << model.vocabSize
            << ",\n  \"n_embed\": " << model.embedDim << ",\n  \"n_layers\": " << N_LAYERS
            << ",\n  \"mlp_scale\": " << model.mlpScale << ",\n  \"head_size\": " << model.headSize
            << ",\n  \"lr\": " << LR << ",\n  \"eps\": " << ADAM_EPS << ",\n  \"opt_count\": " << model.optCount << ",\n  \"params\": [\n";
        for (size_t i = 0; i < model.optWeights.size(); ++i) {
            out << "    {\"offset\": " << model.optOffsets[i] << ", \"count\": " << model.optWeights[i]->size()
                << ", \"grad_is_float\": " << (model.optGradIsFloat[i] ? "true" : "false") << "}"
                << (i + 1 < model.optWeights.size() ? ",\n" : "\n");
        }
        out << "  ]\n}\n";
    }

    //call after forward(): the batch and the per-row losses
    void afterForward(const std::vector<uint32_t>& x, const std::vector<uint32_t>& y) {
        batchFile.write(reinterpret_cast<const char*>(x.data()), (std::streamsize)(x.size() * sizeof(uint32_t)));
        batchFile.write(reinterpret_cast<const char*>(y.data()), (std::streamsize)(y.size() * sizeof(uint32_t)));
        lossFile.write(static_cast<const char*>(model.lossOutBuffer->contents()),
                       (std::streamsize)(model.blockSize * sizeof(float)));
        batchFile.flush();
        lossFile.flush();
    }

    //call after step(): gradientBuffer still holds the gathered gradients
    void afterStep(int step) {
        writeBuffer("grad", step, model.gradientBuffer, model.optCount * sizeof(__bf16), "bf16");
        if (step == 1 || step == 10 || step == 100) {
            writeBuffer("master", step, model.parameterBuffer, model.optCount * sizeof(float), "f32");
            writeBuffer("m", step, model.momentumBuffer, model.optCount * sizeof(__bf16), "bf16");
            writeBuffer("v", step, model.varianceBuffer, model.optCount * sizeof(__bf16), "bf16");
        }
    }
};
