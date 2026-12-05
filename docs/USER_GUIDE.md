# Vextra user guide

Vextra generates sounds from prompts, makes variations of your samples, blends two sounds, and creates drum one-shots. It runs locally on Apple Silicon and exports stereo WAV files for your DAW.

## Open Vextra on your Mac

If this checkout is already set up, open Terminal in the project folder and run:

```sh
bash start_unix.sh
```

For a fresh checkout, follow the [Apple Silicon setup](../README.md#apple-silicon-development-setup). In **Main Settings**, set **Compute Backend** to **mps** to require your Mac GPU. **auto** can select CPU when a GPU is unavailable. Keep **Output Path** set to `output` to save renders inside the checkout.

## Open Vextra Studio

With the [Studio environment](../README.md#vextra-studio-development) set up, double-click **Open Vextra.command** in Finder. It builds the local app on first use and starts it without a dev server. Run `bash scripts/desktop-dev.sh app` to rebuild the launcher’s app after updating Studio.

| Workflow | How to use it |
| --- | --- |
| **Text to sound** | Choose Stable Audio 3, enter a prompt, and set the duration. **Growl preset** selects the installed Small SFX profile and sets up a two-second, single-take render. **Reese** and **Metallic** fill in example prompts. |
| **Checkpoint generation** | Choose a Dance Diffusion checkpoint to generate without a source. |
| **WAV variation** | Choose a Dance Diffusion checkpoint, then choose or drop a source audio file or folder. You can also use a generated Sine, Square, or Saw tone. **Play source slice** auditions the exact segment fed into the render. |
| **Blend two sounds** | Choose a Dance Diffusion checkpoint, then add a source and target. Set **Blend count** to `1` for a midpoint or `3` for both endpoints plus a midpoint. Use **Play source slice** and **Play target slice** to audition each one. |
| **Drum one-shot** | Choose one of the installed Tiny Audio Diffusion drum models. |

Click **Generate sound**. **Advanced** holds the sampler, steps, backend, batch settings, crop offset, checkpoint merging, and export level controls where the model supports them. Studio defaults to Metal and writes to the project’s `output/` folder. Set **Output folder** to render directly to another folder, including a sample drive. Leave **Seed** blank or use `-1` for a different take. In **Checkpoint generation** and **Drum one-shot**, **Tone audition** lets you preview synth notes independently of a render.

The bars beside the render status move while a job is active. The text shows the current stage and how many WAVs are saved when the renderer reports a total. Click the backend badge in the top right for system details. Opening it or clicking **Refresh** takes a single sample of CPU and resident memory for the renderer and its child processes.

Click **Play** in Preview after the waveform loads, or double-click a take to play it directly. Drag the seek slider or use its arrow keys to move through the take. Name a take and click **Keep** to store its WAV in `takes/`. **Take actions** has **Use settings**, **Use as input**, **Save WAV**, **Save preset**, and **Show in Finder**. **Load preset** and **Save preset** start in the project’s `presets/` folder. Expand **Import checkpoint** below Generate to import a local Dance Diffusion `.ckpt`.

**Recent** includes takes from the original UI, including WAVs stored outside the project. If the original WAV is gone, **Use settings** can still restore its render controls. Use **Import WAV** to bring a WAV with no take history into **Keepers**. Large files get a short preview, while reuse and export use the full WAV.

The original desktop remains available from `bash start_unix.sh`. The controls described below refer to that interface.

## Pick a workflow

| I want to… | Model File | Mode |
| --- | --- | --- |
| Describe a growl or sound effect | **Stable Audio 3 — Small SFX** | **Generation** |
| Make a variation of a WAV | A Dance Diffusion checkpoint such as **GWF** | **Variation** |
| Blend two WAVs | A Dance Diffusion checkpoint such as **GWF** | **Interpolation** |
| Generate a drum one-shot | **Tiny Audio Diffusion — Kicks**, **Snares**, **Hi-hats**, or **Percussion** | **Generation** |
| Generate from a Dance Diffusion model without a source | A Dance Diffusion checkpoint such as **GWF** | **Generation** |

## Generate a growl from a text prompt

1. In **Main Settings**, click **Growl Preset**. With the upgraded Small SFX model installed, this selects **Stable Audio 3 — Small SFX** and sets up a two-second render at **8 Stable Audio Steps**.
2. Edit **Text Prompt**. Describe one sound and how it changes from attack to tail.
3. For one take, set **Batch Loop** and **Internal Batch Size** to **1**. Set **Seed** to `-1` for a fresh take and click **Generate**.
4. Select the WAV in **Preview** and click **Play**. Click **Save WAV** to copy a keeper to your sample library, or **Locate** to show the generated file in Finder.

| Sound | Example prompt |
| --- | --- |
| Talking growl | One dry dubstep bass hit with a low yah-oy vowel sweep, gritty mids, and a hard stop. |
| Metallic stab | One short FM bass stab with a sharp metallic attack, a quick downward pitch bend, and a tight sub tail. |
| Neuro reese | One sustained detuned reese bass with slow filter movement, raspy mids, and a steady low end. |

**Prompt** changes the type and character of the sound. **Seed** changes the take. To hear four takes of one prompt, keep the prompt, set **Seed** to `-1`, **Batch Loop** to **4**, and **Internal Batch Size** to **1**. To compare prompt edits, keep a fixed seed and change one phrase at a time.

Repeated renders on the same Stable Audio model and backend reuse the loaded weights. The status line shows **Using loaded Stable Audio** on a repeat render. Stopping a Stable Audio job or rendering with a different model or backend means the next render loads its checkpoint again.

There are two Small SFX entries. **Stable Audio 3 — Small SFX** is the post-trained model for direct generation, using the **Ping-pong** sampler. **Stable Audio 3 — Small SFX (Base)** uses **Euler** and starts at **50 Stable Audio Steps**. Base can still open presets saved with that model. Both use text prompts in Vextra. The source WAV and **Generate Wave Input** controls apply to Dance Diffusion.

## Make a variation of your own sample

1. Select a Dance Diffusion model, such as `gwf-440k_48000_65536.ckpt`, and choose **Variation**.
2. In **Additional Settings**, set **Generate Wave Input** to **None**. Drop a WAV onto **Input Audio Path** or click **Choose Audio File…** next to it.
3. Click **Play Source Slice** to audition the part the model will use. Adjust **Crop Offset (frames)** to start later in the sample. The offset uses the **Sample Rate** in Main Settings. At 48 kHz, **24,000** frames starts half a second in.
4. Set both batch counts to **1**, begin around **0.7 Noise Level**, and click **Generate**. Lower the noise level for a result closer to the source, or raise it to give the model more room to change the sound.

For a folder batch, clear **Input Audio Path**, keep **Generate Wave Input** at **None**, and choose **Input Folder for Variation (if no file)**. Each batch loop processes every supported file in that folder. **Play Source Slice** auditions the first eligible file in filename order. Pick a single WAV when you only want to vary one sound.

## Blend two WAVs

1. Choose a Dance Diffusion model and set **Mode** to **Interpolation**.
2. Keep **Generate Wave Input** at **None**. Put the first WAV in **Input Audio Path** and the second WAV in **Interpolation Target**. The two file pickers each take one WAV.
3. Click **Play Source Slice** and **Play Target Slice**. The same crop offset and chunk size apply to both inputs.
4. Set **Interpolation Count** to **1** for a single midpoint. A count of **3** gives you a take at each end and one in the middle. Leave **Batch Loop** at **1** for a single set.
5. Click **Generate** and audition the results. Try a different pair of source sounds if you want a noticeably different blend.

### Use a synth tone as the source

For Dance Diffusion Variation or Interpolation, choose **Sine**, **Square**, or **Saw** in **Generate Wave Input** to use a synth tone as the source. Enter comma-separated notes such as `C2, C3` in **Wave Notes** and use **Preview Keys** to hear them. **Wave Amplitude (%)** sets the level of that starting tone. In Interpolation, **Interpolation Target** still supplies the second sound.

## Generate drums

Choose an installed **Tiny Audio Diffusion** drum model in **Main Settings**. Pick the model for the sound you want, such as **Kicks** or **Snares**, and click **Generate**. Tiny Audio Diffusion generates stereo one-shots at **44.1 kHz** and **32,768 frames**. **Sampler Settings** lets you change **Steps** for these models.

## Compare Dance Diffusion samplers

With a Dance Diffusion checkpoint selected, go to **Sampler Settings**. **V_DDIM** is Vextra’s default. **V_IPLMS** is the restored sampler from the original Vextra app. For an A/B comparison, render with the same model, seed, step count, and inputs, changing only **Sampler**. For Variation, keep **Noise Level** fixed too.

To blend two compatible Dance Diffusion checkpoints, choose a **Secondary Model** in **Main Settings**. **Secondary Merge Ratio** runs from **0** for the primary model to **1** for the secondary model. Use **0.5** to blend them equally. This blends model weights for the render. To blend two particular WAVs, use **Interpolation**.

## Save and reuse a take

- **Preview** lists each WAV as it finishes. **Stop** ends the current job and keeps completed files.
- Closing the desktop window during a render stops the job, keeps completed WAVs, and exits when cleanup finishes. If Vextra crashes, its Stable Audio worker shuts down when it loses the connection to the app. Completed WAVs remain in **Output Path**.
- Switch **Latest Batch** to **History** in Preview to reopen completed takes after restarting. Select a take to see its model, seed, and prompt when available.
- Click **Keep Take** and give the selected take a name. Vextra saves a copy of its WAV alongside the render settings under the checkout’s `takes/` directory. Switch the Preview view to **Keepers** to browse just the named takes. These copies remain playable if you move or delete the original render.
- Click **Use Settings** to bring the selected take’s model, seed, and other render settings back into the controls. Click **Save WAV** to export a named keeper to your sample library.
- **Volume** controls listening level in Preview. **Normalize WAV** and **Extra headroom** change the exported WAV level. With both checked, normalization leaves about 3 dB of peak headroom.
- **Save WAV** copies the selected take to a location you choose. Vextra also keeps the original generated WAV under **Output Path**, grouped by mode, model or custom batch name, and render batch.
- **Save Preset** stores the selected take’s render settings and actual seed, even if the run started with seed `-1`. Presets default to the checkout’s `presets/` folder. **Load Preset** restores the settings while keeping your current **Output Path**. Keep the referenced model and input files available to render again.
- **Load As Input** places the selected output WAV into **Input Audio Path** and switches to **Variation** when a Dance Diffusion model is selected.

## Add a local model

- **Dance Diffusion.** Open **Importer**, browse to a compatible local `.ckpt`, and enter that checkpoint’s native **Sample Rate** and **Chunk Size**. Leave **Trim training state** checked to retain the inference weights. Click **Import** to copy the checkpoint into the project’s `models/` folder.
- **Stable Audio 3.** Keep the checkpoint, model config, and T5Gemma encoder files together in the appropriate model folder. The optional uv runtime and model folder names are listed in the [Stable Audio setup](../README.md#generate-sound-effects-from-a-text-prompt).
- **Tiny Audio Diffusion.** Keep each drum checkpoint with its matching `config.yaml` under `models/tiny-audio-diffusion/`. Restart Vextra after installing model files manually.

## Try an experimental local fine-tune

Put a small set of WAVs you have permission to train on directly inside a folder under `datasets/`. This terminal workflow fine-tunes the output block of an existing Dance Diffusion checkpoint. The rest of the model is frozen, and the run uses the local PyTorch environment with telemetry disabled.

For a 48 kHz GWF checkpoint with 65,536-frame chunks, run this from the project root:

```sh
bash scripts/uv-local.sh run --offline --locked python -m scripts.finetune_sample \
  models/gwf-440k_48000_65536.ckpt datasets/my-bass-wavs training_checkpoints/my-bass-test \
  --device mps --sample-rate 48000 --frames 65536 --steps 2
```

Run the same command with `--steps 4 --resume --export` to continue from the saved second step and write an inference `.ckpt`. The step count is the total, so this resumes for two more updates. Keep the input WAVs, initial model, seed, learning rate, audio format, and backend the same when resuming. The run writes `state.pt` after each completed update. Import the exported `.ckpt` through **Importer** using the same sample rate and chunk size.

Use the two- and four-step runs to check that the training workflow works. Judge sound quality with longer runs and a broader dataset.

## Troubleshooting

| What you see or hear | What to check |
| --- | --- |
| The file picker grays out my WAV | Use **Choose Audio File…** next to **Input Audio Path** or **Interpolation Target**. **Choose Folder…** only selects directories. |
| **Sampler** is missing | Select a Dance Diffusion model for the DDIM/IPLMS picker. For Stable Audio, adjust **Stable Audio Steps** in **Main Settings**. |
| I got a whole folder of variations | Put one WAV in **Input Audio Path** and set both batch counts to **1**. |
| My variation sounds almost the same | Audition the input slice, raise **Noise Level** a little, and try a new seed. For a larger change, try Interpolation with a contrasting second WAV. |
| My output is quiet or sounds like noise | Check **Volume** in Preview and audition the source slice if you used one. Try **Normalize WAV**, then check whether another seed, noise level, or model gives you a usable sound. |
| Stable Audio or **Growl Preset** is missing | Check that the model folder contains the checkpoint, model config, and text encoder, then restart the app. If Vextra asks for the optional runtime, follow the [Stable Audio setup](../README.md#generate-sound-effects-from-a-text-prompt). |

See [Compatibility](COMPATIBILITY.md) for verified backend behavior and the status of other platforms.
