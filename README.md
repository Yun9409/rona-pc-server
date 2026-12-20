# RONA PC 서버

외부 프로그램을 따로 켜지 않고, 이 서버 하나만 실행하면 PC의 GPU로 **LLM 채팅**과 **이미지·영상 생성**을 필요할 때만 올려서 제공합니다.
VRAM이 제한된 GPU에서도 부딪히지 않도록 LLM과 이미지·영상 엔진을 **번갈아서만** 사용합니다.

- 권장 사양: VRAM 8GB 이상 GPU(NVIDIA CUDA · AMD ROCm · Vulkan 지원, 미감지 시 CPU 폴백) 및 시스템 RAM 16GB 이상. 실행 시 GPU VRAM과 CPU 구성을 자동 감지해 권장 프리셋을 조정합니다.
- 모바일 앱(RONA)의 `Server` 모드와 라나(rona-mod-lana)의 `Server` 실행 백엔드에서 바로 연결할 수 있습니다.

## 빠른 시작

Windows는 `start.bat`, 그 외는 `start.sh`를 실행하세요. Node.js 20 이상이 필요합니다.

1. 처음 실행하면 런타임이 없을 때 `llama-server`, `sd-server`, CUDA 런타임 DLL을 자동으로 내려받고 SHA256을 검증한 뒤 `runtime/` 에 보관합니다.
2. 브라우저에서 `http://127.0.0.1:8787/settings` 를 열어 모델 폴더를 지정합니다.
3. `http://127.0.0.1:8787/` 에서 라나 화면을 바로 쓸 수 있습니다.
4. 다른 기기에서 접속할 때는 콘솔에 표시되는 API 토큰을 `Authorization: Bearer <토큰>` 으로 보내면 됩니다.

개발 환경에서는 다음 명령을 사용합니다.

```
npm install
npm run build
npm test
npm start
```

## CUDA 런타임 (CUDA Toolkit 설치 불필요)

- 시작할 때 PC에 설치된 호환 CUDA 12.x 런타임(`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`)을 먼저 찾습니다.
- 없거나 버전이 맞지 않으면 `runtime/cuda/` 의 번들 DLL을 우선 사용하도록 자식 프로세스의 `PATH` 를 구성합니다.
- `node scripts/bundle-runtime.mjs` 로 미리 받아 둘 수 있고, `--dry-run` 으로 내려받을 파일과 SHA256만 확인할 수 있습니다.
- 릴리스에는 가볍게 받는 패키지(`rona-pc-server-vX.Y.Z.zip`)와 런타임이 들어 있는 패키지(`...-win-cuda-bundle.zip`)가 함께 올라갑니다.
- `/api/status` 와 콘솔에 장치 이름, 전체·사용 가능 VRAM, 사용 중인 CUDA 경로와 백엔드가 표시됩니다. 감지 순서는 NVIDIA(CUDA) → ROCm → Vulkan → CPU 입니다.

## 모델 폴더 공유

파일을 복사하지 않고 폴더를 그대로 읽습니다.

- `comfyui_models_root`: 공유 모델 루트 폴더. `checkpoints`, `diffusion_models`, `unet`, `loras`, `vae`, `clip`, `text_encoders` 하위 폴더를 자동 인식합니다.
- `llm_dirs`, `checkpoint_dirs`, `diffusion_dirs`, `lora_dirs`, `vae_dirs`, `text_encoder_dirs`, `draft_mtp_dirs`: 카테고리별로 직접 지정하는 폴더 목록입니다.
- `.gguf`, `.safetensors`, `.ckpt`, `.pt` 파일을 재귀 스캔합니다. API는 안전한 ID만 사용하며 임의 경로나 `..` 는 받지 않습니다.

## VRAM 상호배타 상태 머신

상태: `IDLE` / `LLM_LOADING` / `LLM_READY` / `LLM_GENERATING` / `SD_LOADING` / `SD_GENERATING` / `UNLOADING`

- 모든 작업은 하나의 큐로 직렬화됩니다.
- 채팅 요청이 오면 LLM을 자동으로 올리고, 모델이 바뀌면 기존 프로세스를 끝낸 뒤 다시 올립니다. 응답이 끝날 때마다 미사용 타이머(기본 300초)가 다시 시작되고, 시간이 지나면 `llama-server` 를 종료해 VRAM을 모두 돌려줍니다.
- 이미지 요청이 오면 LLM을 먼저 종료하고 종료를 확인한 뒤 `sd-server` 를 올립니다. 생성이 끝나거나 실패·취소되면 바로 종료합니다(기본 0초, 유예 시간은 설정 가능).
- 수동 해제는 `POST /api/engine/unload`, 이미지 취소는 `POST /api/sd/jobs/{id}/cancel` 입니다.

## LLM 상세 설정 (모델별 프리셋 저장)

- 오프로드·메모리: 자동 적합(`--fit`, `--fitc`), GPU 레이어(`-ngl`), MoE 오프로드(`--cpu-moe`, `--n-cpu-moe`), 텐서 단위 배치(`--override-tensor`), KV 오프로드, 로딩 방식(mmap·no-mmap·mlock), 멀티 GPU 분할(`--split-mode`, `--main-gpu`)
- 어텐션·KV 캐시: Flash Attention(자동·켬·끔), K/V 캐시 양자화(f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl, f8_e4m3), `--swa-full`
- 컨텍스트·배치·스레드: `--ctx-size`, `--batch-size`, `--ubatch-size`, `--parallel`, `--threads`, `--threads-batch`, `--prio`
- MTP·투기적 디코딩: 방식 선택, 드래프트/MTP GGUF 선택, `--spec-draft-n-max`, `--spec-draft-p-min`
- 템플릿·샘플링: `--jinja`, 추론 모드, temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, frequency_penalty, seed, max_tokens, 추가 CLI 인자
- 안전 가드: V 캐시를 양자화했는데 Flash Attention이 꺼져 있으면 자동으로 켭니다. MTP를 켜면 병렬 슬롯을 1로 고정하고 추가 VRAM 안내를 보여줍니다.
- 실행 전에 `llama-server --help` 로 현재 바이너리가 지원하는 플래그만 골라 전달합니다.

## 이미지 상세 설정

Flash Attention, 가중치 CPU 오프로드, 텍스트 인코더·VAE CPU 유지, VAE 타일링과 타일 크기, 가중치 양자화 타입, 스레드 수, 추가 CLI 인자를 모델별로 저장합니다. 현재 GPU VRAM에 맞는 권장 프리셋 버튼이 있습니다.

## API

| 경로 | 설명 |
| --- | --- |
| `GET /api/status` | GPU·CUDA·VRAM·엔진 상태 |
| `GET /api/models`, `POST /api/models/rescan` | 모델 목록과 재스캔 |
| `GET/PUT /api/config` | 서버 설정 |
| `GET/PUT /api/presets` | LLM·이미지 프리셋(모델별) |
| `POST /api/engine/unload` | 모든 엔진 종료 |
| `GET /v1/models`, `POST /v1/chat/completions` | OpenAI 호환 채팅(SSE 지원) |
| `POST /api/sd/generate`, `GET /api/sd/jobs/{id}`, `GET /api/sd/jobs/{id}/image`, `POST /api/sd/jobs/{id}/cancel` | 이미지 생성 작업 |
| `GET /settings` | 설정 웹 화면 |
| `GET /` | 라나 화면 (PC용 브리지 자동 주입) |

`/api`, `/v1`, `/outputs` 는 Bearer 토큰이 필요합니다. 이 PC(127.0.0.1)에서는 설정에 따라 토큰 없이 쓸 수 있습니다.

이미지 생성 단계 표시: `LLM 종료 중` → `이미지 모델 로드 중` → `생성 중` → `메모리 정리 중`

## 라나 화면 갱신

```
node scripts/sync-lana.mjs [라나 dist 경로]
```

`rona-mod-lana` 의 빌드 결과를 `public/lana/` 로 복사합니다. 서버는 `/` 에서 이 화면을 서빙하면서 PC용 브리지(`window.__RONA_HOST__`)를 주입해 PC 브라우저에서도 같은 화면으로 생성하고, 결과를 출력 폴더에 저장합니다.
