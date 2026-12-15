# pp-conv

> Licensing notice: source-available, non-commercial, **not open source** (not OSI-approved).
> See [LICENSE.md](LICENSE.md).

Magyar gyors indítás [lent](#gyors-indítás).

**pp-conv** turns pictures and audio into songs for [PraiseProjector](https://praiseprojector.hu): a
long-running REST service with a web page, delivered as a container image (Podman, Docker or
wslc; there are no native builds).

| Operation | Input | Output |
|---|---|---|
| `auto` (the default) | any picture, PDF or recording below | `.mxl` for sheet music, `.chp` for a song sheet or recording, a ZIP with one `.chp` per song when a page holds several |
| `chords` | photo, scan or screenshot of lyrics with chords, or a PDF of them (up to 12 pages) | ChordPro page (`.chp`) |
| `chords-split` | the same, a page (or PDF) with several songs | ZIP, one `.chp` per song |
| `score` | sheet music picture or PDF | compressed MusicXML (`.mxl`) |
| `audio-song` | Audio or video file with a decodable audio stream, up to 15 minutes | ChordPro draft with lyrics, chords and instrumental grids (`.chp`) |

Reading a song sheet needs a vision model, and starting llama-server with a model takes from
seconds to minutes. The service keeps **one llama-server running** between requests; it is
replaced only when a job asks for another model, device, context size, thread count or server
argument, and stopped after a configurable idle time. PraiseProjector (or any client) sends a
picture, follows the job and fetches the result for its own import.

The **image contains no model**. Vision models are downloaded at run time (from the web page,
or by the first job that needs one) into the data volume, resumably and verified against the
SHA-256 pinned in [models.json](pic2chp_core/models.json). Score conversion and the automatic
detection need no model.

## How the pictures are read

**Song sheets** ([pic2chp_core](pic2chp_core)). Local vision models read lyrics and chord
names very well but cannot say reliably where a chord stands. So the model only reads (a row
of chords, then the lyric row below it) and the picture is measured
([geometry.py](pic2chp_core/geometry.py)): Tesseract finds the lyric words, the chord symbols
above a lyric row are located as ink blobs and cut into as many symbols as the model read, and
each chord goes to the syllable below its left edge. Before that the picture is turned upright
and scaled ([prepare.py](pic2chp_core/prepare.py)); doubtful chord rows are read again, and
where the model's word is not in the dictionary but Tesseract read a known word there,
Tesseract's word wins. Handwriting: the text is read well by the larger models, chord
positions only approximately. A PDF song sheet is rendered with Poppler and read page by page
(at most 12 pages): at 300 DPI, or a page that is one picture (a scan, a screenshot printed to
PDF) at that picture's own resolution when it is lower, so it is never enlarged. A song going
on over a page break stays one song, and with `chords-split` a page that begins with a title
begins a new one.
The default PDF layout detects two columns under a shared heading and reads the left column
first. When the PDF has selectable text in a column, the model also receives that text
to check its reading of the picture. Use **PDF song sheet layout** to force whole-page reading or select **Two columns**
for less distinct layouts. Section labels carry across paragraph, column and page breaks.
Instrumental passages use ChordPro grid blocks with unbracketed chords.
On PDF song sheets, short staves stored as embedded pictures are cropped and read by
Audiveris. The service uses PraiseProjector's MusicXML importer to add abcjs-compatible
`{start_of_abc}` blocks at the corresponding places in the `.chp`. If an excerpt cannot
be converted, the chord result is still available and the job log explains what happened.
Recognition warnings for converted excerpts also appear in the job log.
With a vision-language model, the transcriber marks printed headings and the same model
classifies them using the following lines. This second pass can choose a section type or
a comment. The service keeps the transcribed lyrics and chords and writes the block boundaries.

**Sheet music** ([pic2mxl_core](pic2mxl_core)). Audiveris does the optical music recognition
and exports compressed MusicXML; screenshots whose staff lines are only a few pixels apart are
enlarged first, because Audiveris needs about 10 pixels between staff lines. A PDF is rendered
at 400 DPI. When the MusicXML has no tempo and the initial quarter-note tempo can be read
from the PDF's text, the service restores it. PraiseProjector's own MusicXML importer
turns the result into ABC notation.

**Automatic detection** ([detect.py](ppconv/detect.py), a fraction of a second, no model).
Staff notation is recognised by its staves: five thin, equally spaced lines with larger gaps
around them, running across a large part of the page; pictures lying on their side are tried
turned as well. A picture with staves goes to Audiveris (`.mxl`), any other to the vision
model, which reads it the way `chords-split` does: one song gives a `.chp`, several give a
ZIP. A PDF is judged by its first three pages, rendered with Poppler at 200 DPI (a page that
is one picture at most at its own resolution): staves on one of them make it sheet music
(Audiveris reads the PDF itself), otherwise it is a song sheet. A short music excerpt below a
substantial body of lyrics stays on the song sheet route. A PDF that Poppler cannot render
goes to Audiveris. An upload with an audio stream takes the `audio-song` route. The job reports
the chosen `route` (`score`, `chords-auto` or `audio-song`),
`detected` (kind, number of staves, line spacing, reason) and the result's name and media
type. Ruled paper, chord diagrams and lyric text are not taken for staves; when
the guess is wrong, ask for the operation explicitly.

The default model for CPU-only conversion is `visionpsy2-850m` at Q8_0, tuned for printed chord
sheets. On a GPU the default is `qwen35-9b` at Q8_0, the higher-quality model for printed and
handwritten sheets. A smaller GPU can run it with CPU offload, or you can select a smaller model.
The Models page measures the GPU memory and the system memory and recommends the best model
and quantization that fits (the `recommend` list of [models.json](pic2chp_core/models.json)).
Any other GGUF vision model of Hugging Face can be added there too.

## Audio song conversion

Choose or drop a recording on the Jobs page, or submit it over REST with `auto` or `audio-song`.
In automatic mode the service selects `audio-song` when FFmpeg finds an audio stream, even if
the file has no extension or the upload uses a generic content type. FFmpeg decodes the first
audio stream. This covers self-contained recordings such as M4A, AAC, Opus and WMA as well as
video containers such as MP4 and WebM. Chordino estimates the harmony. `whisper.cpp` compares
a continuous transcript to overlapping windows with stereo centre enhancement. The writer places
chords in the lyrics and writes instrumental sections as grids. Review the words, chord names and
section boundaries against the recording. The syllable start times are estimated within words.

The Jobs page shows the current audio stage and the work reported by each tool, such as completed
Demucs chunks and the current Whisper clip. The overall percentage is an estimate. Running jobs
with a stage counter also expose its current text as `stageDetail` in the REST API.

On the **Models** page, **Speech-to-text models (Whisper)** shows installed weights and lets you
download a preset or set the default for audio transcription. Use **Whisper model**
(`audio_whisper_model`) in a job to override that default.
All four presets support Hungarian. The selected model is downloaded into `/data/models` on first
use. To import a verified local copy, put the matching file in `/import` and enable **Offline** to
limit the job to local model files.

| Model | API value | File | Download |
|---|---|---|---|
| Small Q5_1 | `small` | `ggml-small-q5_1.bin` | 190 MB |
| Medium Q5_0 | `medium` | `ggml-medium-q5_0.bin` | 539 MB |
| Large v3 Turbo Q5_0 (default) | `large-v3-turbo` | `ggml-large-v3-turbo-q5_0.bin` | 574 MB |
| Large v3 Q5_0 | `large-v3` | `ggml-large-v3-q5_0.bin` | 1.08 GB |

**Whisper device** (`audio_whisper_device`) chooses where the transcription runs. `auto`, the
default, uses the GPU when the model and its work buffers (about 1.2 GB beside the file size) fit
in its free memory, and the CPU otherwise or when the GPU run fails. `gpu` requires the GPU, and
`cpu` leaves it alone. The image has the GPU build for the backend of its base image (CUDA or
Vulkan); an image on the CPU-only base has none. The CUDA build of `whisper.cpp` uses CUDA 13: it
needs an NVIDIA driver 580 or newer and a Turing or later card (GTX 16xx, RTX 20xx and up). With
an older driver or card Whisper runs on the CPU, while the vision model still uses the GPU.

The default singing language is Hungarian.
Use the optional `audio_lyrics` switch to align known lyrics to the recognised words. With valid
LRC timestamps, the service places chords directly at the supplied times. The title and composer
come from the audio tags or the optional overrides. If the metre estimate is weak, supply a time
signature in the advanced options. The audio song uses German/Hungarian chord names by default.

The experimental singing pipeline has two configurable switches.

- **Separate singing** (`audio_vocal_filter`, on by default) uses the 169 MB HTDemucs Fine-tuned
  vocal model on the CPU. Whisper transcribes the entire isolated vocal track at its original
  timestamps and also reads the full mix for comparison. Chordino and the beat estimator use the
  original recording. The **Vocal separation (Demucs)** section on the Models page manages the model
  and saves the default for new jobs. For offline use, put `htdemucs_ft_3.onnx` and
  `htdemucs_ft_3.json` in `/import` or run the separator once with model downloads enabled.
  The first online conversion downloads the separator if needed. Turn this setting off to skip
  vocal separation and its CPU cost. If the separator cannot run, Whisper uses the full mix and
  overlapping clips. If the isolated track yields no words, Whisper uses the full mix.
- **Review lyrics with Qwen** (`audio_lyric_review`) uses Qwen3.5 9B Q8_0 and the service's local
  llama-server. For low-confidence words, it can select an alternative Whisper transcribed at the
  same point in the recording. Ambiguous words keep their original wording. The model uses the
  same cache as the picture converter. If the required files are unavailable offline, the job
  retains the Whisper reading.

With **Keep files**, the job preserves the chord timings in `chords.json`, the beat analysis in
`beats.json` and, when available, the timestamped singing analysis in `singing.json`. This includes
the vocal model used and any alternative Whisper readings and review decisions. Supplied lyrics take priority
when they align to the recording.

```sh
curl -F file=@song.mp3 -F operation=audio-song http://127.0.0.1:8787/api/convert -o song.chp
curl -F file=@song.mp3 -F operation=audio-song \
     -F 'options={"audio_vocal_filter":true,"audio_lyric_review":true,"keep":true}' \
     http://127.0.0.1:8787/api/convert -o song.chp
curl -F file=@song.flac -F operation=audio-song \
     -F 'options={"keep":true,"audio_lyrics":"[00:02.30]First line\n[00:07.10]Second line"}' \
     http://127.0.0.1:8787/api/convert -o song.chp
```

## Build and run

```bat
build.cmd      :: <engine> build -t localhost/pp-conv:latest .
run.cmd        :: <engine> run ... -p 127.0.0.1:8787:8787 -v pp-conv-data:/data (+ GPU) -> http://127.0.0.1:8787/
```

Both use the first container engine that answers: **Podman**, **Docker** or **wslc** (WSL
containers), as [engine.cmd](engine.cmd) decides; `set PPCONV_ENGINE=wslc` (or `podman`,
`docker`) picks one. Every engine keeps its own images, so build and run with the same one.
`run.cmd` hands the GPU over: Podman gets WSL's `/dev/dxg` and `/usr/lib/wsl` (no NVIDIA
container toolkit needed), Docker and wslc get `--gpus all`; `set PPCONV_GPU=none` starts the
service without a GPU. (wslc has no `--init` and restarts only with `--restart always`;
run.cmd takes care of that.)

Extra options can be appended to both: `build.cmd --build-arg
BASE=ghcr.io/ggml-org/llama.cpp:server-cuda13` (CUDA 13; `server` for a CPU-only image,
`server-vulkan` for Vulkan), `run.cmd -v my-model-cache:/import:ro` (copy models from an
existing llama.cpp / Hugging Face cache instead of downloading them), `run.cmd -e
PPCONV_TOKEN=secret`. `run.cmd` replaces an existing `pp-conv` container; the data volume
stays. On Linux or macOS the same two commands:

```sh
podman build -t localhost/pp-conv:latest .
podman run -d --name pp-conv --init --restart unless-stopped -p 127.0.0.1:8787:8787 \
       -v pp-conv-data:/data --device nvidia.com/gpu=all localhost/pp-conv:latest   # Linux, CDI
docker run -d --name pp-conv -p 127.0.0.1:8787:8787 -v pp-conv-data:/data --gpus all localhost/pp-conv:latest
```

`/data` holds `settings.json`, `custom-models.json` (the models added on the page),
`eta-history.json` (how long earlier jobs took, for the remaining time), `logs/llama-server.log`
and `models/`. A folder mounted at `/import` is searched for the pinned
files: a llama.cpp / Hugging Face cache (by SHA-256), another pp-conv model folder, or plain
`.gguf` files by name and size. The page shows which quantizations are there; installing one
then copies it, verified, instead of downloading it.

| Variable | Meaning |
|---|---|
| `PPCONV_TOKEN` | require this token for the API (`Authorization: Bearer …`, `X-PP-Token` or `?token=`); the page asks for it |
| `PPCONV_CORS_ORIGINS` | web origins (comma separated, `*` for any) whose pages may call the API |
| `PPCONV_ALLOWED_HOSTS` | host names the service may be addressed by besides `localhost` and IP addresses (`*`: any) |
| `PPCONV_IMPORT` | model folders to copy pinned files from (default `/import` when it exists) |
| `PPCONV_DATA`, `PPCONV_HOST`, `PPCONV_PORT`, `PPCONV_WORK` | data folder, listen address and port, job folder |
| `HF_TOKEN` | Hugging Face token, for gated models |

Access rules: a request whose `Host` is not an IP address, `localhost` or an allowed name is
refused (DNS rebinding); a request that changes something and comes from a web page of another
origin is refused unless that origin is allowed for CORS. Clients that are not browsers (the
Electron main process, curl) send no `Origin` and are not affected. The preflight of an allowed
origin also answers Chromium's private network question (`Access-Control-Allow-Private-Network`),
so a page on https may call the service on this computer. The service has no user accounts:
publish it beyond the local machine only with a token.

## PraiseProjector

In PraiseProjector, **Settings → Picture conversion** takes the service's address (and the
token, if one is set); the song importer then accepts pictures, sends them to `auto` or the
chosen operation, follows the job and imports the `.chp`, the songs of the `.zip` or the `.mxl`
(as ABC notation). The desktop app sends its requests from the Electron main process, so it
needs no CORS setting, and it can install the service itself: it finds Podman, Docker or wslc,
downloads the latest release of this repository (the default branch while there is none),
builds the image (the CPU-only `BASE` when the computer has no NVIDIA card) and starts the
container as `run.cmd` does. The web app (and the Android app) calls the service from the
page: start it with the page's origin, e.g. `run.cmd -e PPCONV_CORS_ORIGINS=https://praiseprojector.hu`;
from an https page only an https address or the service on the same device is reachable.

## Web page

* **Jobs**: send pictures (automatic or a chosen operation) with any switches; every job (from
  the page or over REST) with its state, what the detection found, progress, stage, log,
  timing with the estimated remaining time, result download and cancel. Chord results are
  previewed; with the *Keep files* switch the intermediate files (prepared picture, the model's
  raw answer, the measuring trace, the Audiveris log) stay downloadable.
* **Models**: one compact row per model (installed, downloading and `/import` quantizations at a
  glance); opened, every quantization with its size, how it fits this machine (in the GPU, GPU +
  system memory, CPU, too large) and its state; download (with progress, resumable,
  cancellable), copy from `/import`, delete, make it the default. The GPU, its memory and the
  system memory with the recommended model. Any Hugging Face GGUF vision model (single-file
  quantizations and an `mmproj` projector) can be added, and the other quantizations of a
  built-in model pinned; both are pinned by size and SHA-256 when added. Disk space; other files
  in the model folder. The loaded model: state, device, load time, idle unload countdown, load
  and unload buttons, llama-server's log. Detected GPUs, bundled backends, Audiveris and its
  OCR languages.
* **Settings**: the default value of every switch (used when a request does not set it) and
  the service settings: idle unload time (default 30 min, 0: never), loading the default
  model at start, job retention, queue limit, parallel score jobs, upload limit.

## REST API

Answers are JSON unless a file is returned. Switches are passed as a JSON object keyed by
switch id (`options`); `GET /api/capabilities` lists the operations (`auto` with its possible
`outputs`) and every switch with its type, short texts, allowed values (models with their
installed state, quantizations with the models they exist for, the devices of the bundled
backends), range, default and the operations it applies to. Switches with `"scope": "server"`
(model, quant, hf, device, threads, ctx, server_args) decide how llama-server runs: a different
value loads the model again.

For printed chord sheets, selecting **CPU** uses **VisionPsy2-850M** by default. The preset
defaults to Q8_0 and uses the measured chord placement method. Enable **LightOnOCR chord review**
in the advanced recognition options to review doubtful chord rows. The service sends cropped strips in one
batch per document and keeps one llama-server model loaded at a time. An accepted
strip must contain the number of chord symbols measured in the picture. Offline
jobs can use the review after both Q8_0 presets have been installed.

| Use | Example chord options |
|---|---|
| Printed sheets on CPU | `{"model":"visionpsy2-850m","device":"cpu","ocr_reread":true}` |
| Qwen3.5 9B on a CUDA card with less VRAM | `{"model":"qwen35-9b","quant":"Q8_0","device":"cuda","ctx":8192,"server_args":"--n-gpu-layers 14"}` |

The Qwen example puts 14 layers on the GPU and uses system RAM for the remaining
layers. The context size also limits the combined image, prompt and answer tokens.

| Request | Answer |
|---|---|
| `POST /api/jobs` | start a job: the file as the raw body with `?operation=…&format=.jpg&name=…&options=<JSON>`, or `multipart/form-data` with `file`, `operation`, `options`, `name`; no operation means `auto`; `202` with the job and `Location` |
| `POST /api/convert` | the same, but waits and answers with the result itself (`X-PP-Job` header; the `Content-Type` and the `Content-Disposition` file name tell what it is); `422` + job when it failed, `409` when cancelled, `202` + job after `?timeout=` seconds |
| `GET /api/jobs/{id}` | the job: `state` (`queued`, `running`, `done`, `failed`, `cancelled`), `percent`, `stage`, `error`, `log`, `position` in the queue, `eta` (see below), `route`, `detected`, `resultName`, `mediaType`, switches; `?since=<revision>&wait=30` waits for a change |
| `GET /api/jobs/{id}/result` | `.chp` (`text/plain; charset=utf-8`), `.zip` (`application/zip`) or `.mxl` (`application/vnd.recordare.musicxml`); `?wait=30` waits for it |
| `GET /api/jobs/{id}/input`, `…/files/{path}` | the uploaded picture; kept intermediate files |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | cancel; cancel and remove. `DELETE /api/jobs?state=finished` clears finished jobs |
| `GET /api/jobs`, `GET /api/status?since=<revision>&wait=25` | the job list; everything the page shows, long-polled |
| `GET /api/models`, `POST /api/models/download` `{"model","quant"}`, `POST /api/models/downloads/{id}/cancel`, `DELETE /api/models/{model}/{quant}`, `DELETE /api/models?path=…` | model management; the listing also gives the `machine` (GPUs, VRAM, RAM, CPU threads), per quantization the estimated memory `need` and `fit` (`gpu`, `mixed`, `cpu`, `no`) and the `recommended` model and quantization |
| `POST /api/vocal-separation/model`, `DELETE /api/vocal-separation/model` | download or remove the pinned Demucs model and its companion file; the model state appears under `vocalSeparator` in `GET /api/models` |
| `POST /api/models/lookup` `{"repo":"org/name"}`, `POST /api/models/add` `{"repo","label","description","args","mmproj"}`, `DELETE /api/models/{model}` | what a Hugging Face repository offers; add it (pinned at its current commit; a built-in model's repository adds its other quantizations); remove an added model with its files |
| `GET /api/llm`, `POST /api/llm/load` `{"options":{…}}`, `POST /api/llm/unload`, `GET /api/llm/log` | the loaded model |
| `GET /api/devices`, `POST /api/devices/refresh` | GPUs and engines |
| `GET /api/settings`, `PUT /api/settings` `{"defaults":{…},"service":{…},"replaceDefaults":bool}` | saved defaults (`null` removes one) and service settings |
| `GET /api/health` | `{"status":"ok"}`, without a token |

```sh
curl -F file=@picture.jpg -OJ http://127.0.0.1:8787/api/convert      # auto: picture.chp, .zip or .mxl
curl -F file=@sheet.jpg -F operation=chords http://127.0.0.1:8787/api/convert -o sheet.chp
curl -F file=@page.jpg -F operation=chords-split -F 'options={"model":"qwen35-4b"}' \
     http://127.0.0.1:8787/api/convert -o songs.zip
curl --data-binary @score.png -H "Content-Type: image/png" "http://127.0.0.1:8787/api/jobs?operation=score"
curl "http://127.0.0.1:8787/api/jobs/<id>/result?wait=60" -o score.mxl
```

Jobs: the detection of automatic jobs runs on a queue of its own; chord jobs share the loaded
model and run one after the other; score jobs run on their own queue next to them. A job whose
model is not installed downloads it first (stage `download-model`) unless the `offline` switch
is set; cancelling the job does not cancel that download (it is listed on the Models page).
Cancelling a running job stops it at its next progress point: the model's streamed answer
(llama-server drops the request), a chord row, an Audiveris log line (Audiveris is killed).
Finished jobs and their results are kept for the retention time (default 2 hours) and are lost
when the service restarts.

The progress `percent`: `detect` 1 for automatic jobs; for chords `download-model` 3–11,
`load-model` 11, `prepare-image` 12, `prompt` 20–35 (llama-server's prompt progress),
`generate` 35–80 (tokens against the answer limit), `align-chords` 80–97, `write` 98; for
scores the Audiveris steps 6–90 and `audiveris-export` 94.

The remaining time `eta` of a running or waiting job: `{"seconds": 95, "basis": "history"}`, or
`null` when the service cannot tell yet; a waiting job also has `startsIn`, the seconds until a
worker of its queue is free. `basis` is `history` (earlier jobs of the same kind on this
service), `progress` (no such job yet: the pace of this one) or `queue`. The estimate counts the
work (per page, per minute of audio) apart from the stages that only download or load a model:
a model that is already loaded adds nothing, a download goes at its measured speed, and a load
takes as long as it took before. Each successful job adds to `/data/eta-history.json` per route,
device (CPU or the GPU's name) and model. The value is computed when the job is answered;
between answers, count it down on the client.

## Layout

```
├── Dockerfile, build.cmd, run.cmd   the image and the service container
├── engine.cmd                       podman / docker / wslc detection for both
├── packaging/                       pinned downloads (deps.json, fetch.py), Vulkan graft
├── pp-conv.py                       entry point (the image's ENTRYPOINT)
├── ppconv/
│   ├── app.py        the service: settings, models, llama-server host, devices, jobs
│   ├── api.py        REST endpoints;  web.py: HTTP server, uploads, access rules
│   ├── detect.py     automatic choice: staves (sheet music) or not (song sheet)
│   ├── pdfpages.py   PDF pages as pictures (Poppler) for the detection and PDF song sheets
│   ├── jobs.py       queues, routing of automatic jobs, workers, progress, cancellation, retention
│   ├── eta.py        remaining time: learned job durations, setup stages, queue waits
│   ├── engines.py    detection, chord jobs and score jobs as job runners
│   ├── llmhost.py    one llama-server kept running between jobs, idle unload
│   ├── models.py     installed state, downloads, local copies, deletion
│   ├── catalogue.py  models and quantizations added from Hugging Face
│   ├── hardware.py   memory and GPUs, what fits, the recommendation
│   ├── options.py    the switches of both engines and the service
│   ├── settings.py   saved defaults and service settings
│   └── static/       the web page (no build step)
├── pic2chp_core/     song sheet reading: model catalogue, llama-server, the ruler, ChordPro
└── pic2mxl_core/     sheet music reading: Audiveris, picture enlarging
```

The test suite is kept outside this repository, because its sample pictures are copyrighted
songs.

## Gyors indítás

```bat
build.cmd
run.cmd
```

Ezután a <http://127.0.0.1:8787/> oldalon a **Models** fülön tölthető le (vagy másolható át egy
korábbi modell-gyorsítótárból) a látásmodell, a **Settings** fülön állíthatók be a
konvertálások alapértelmezett kapcsolói, a **Jobs** fülön pedig látszik minden folyamatban lévő
vagy befejezett konvertálás, a REST-en indítottak is. Művelet megadása nélkül a szolgáltatás a
kép alapján dönt: kottából `.mxl`, dalszövegből `.chp` (több dalnál `.zip`) lesz. A modell a
jobok között betöltve marad; tétlenség esetén (alapból 30 perc után) a szolgáltatás leállítja.

## License

pp-conv is licensed under the PolyForm Noncommercial License 1.0.0
([LICENSE.md](LICENSE.md), full text in [POLYFORM-NONCOMMERCIAL-1.0.0.txt](POLYFORM-NONCOMMERCIAL-1.0.0.txt)).
Commercial use requires a separate written commercial license. The third-party software in
the image keeps its own license: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
