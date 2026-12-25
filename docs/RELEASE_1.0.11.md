# Brahma Desk v1.0.11 Early Access

## Create a photo

1. Open **Model Setup → Image**, select **Stable Diffusion 1.5**, and download its 2.13 GB FP16 checkpoint into your chosen model folder. Model files are separate from the installer.
2. In Chat, click **+ → Create image**, describe the photo, then click **Create**. No text model is required.
3. Allow several minutes for CPU generation. Use **Save PNG** under the 512 × 512 result. The original is saved with the conversation in the local profile database. Deleting the chat removes its stored images. Exported files are independent.

Photo generation uses a separate local [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1260-4aaf34b) CPU executable. The package includes the command-line tool, DLLs and notices. It does not start an image server. See the [model files](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive) and [Stable Diffusion 1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) for usage and limitations. Prompts are passed as local process arguments and may also appear in exported PNG metadata. Review images before sharing.

## Ask about an image

Install both **SmolVLM 256M Instruct** and **SmolVLM vision projector** from the Image tab. Use **+ → Ask about a photo** or drop a JPEG, PNG or BMP into the chat composer. Ask about one image at a time, up to 5 MB. The input photo is used for that chat session. Answers are saved. This mode cannot edit or generate photos.

## Additional text models

In **Model Setup**, select a CPU preview and click **Use in Chat**. These exact GGUF files are available alongside the existing Qwen models.

- Llama 2 7B Chat and Llama 3.2 1B Instruct
- Gemma 2 2B IT and Gemma 3 270M IT
- Phi-3.5 Mini Instruct and Phi-4 Mini Instruct
- Mistral 7B Instruct v0.3 and Mamba 130M

BhramaEngine handles text and visual understanding natively. The CPU previews check the model checksum, load on each request and use greedy decoding with a 256-token reply limit. Chat formatting and context are limited. Mamba is a completion model. Use the × beside a preview to return to your configured server model. Qwen retains adjustable placement and CUDA acceleration. Full MoE checkpoints remain unverified and are excluded from the desktop catalog.

Windows x64 • Early Access • unsigned installer. Check the SHA-256 checksum before running setup.
