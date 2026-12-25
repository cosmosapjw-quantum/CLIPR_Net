# CLIPR-Net v1.0.0 감사 정오표와 1.0.1rc1의 계약

2026-12-21 · [공개 영수증](../production/publication.json) · [교정한 배포 설명](../production/v1.0.0_corrected.md) · [연구 계획](roadmap_v1.3.0_ko.md)

v1.0.0의 태그, 빌드, P0–P11, 사전 등록과 원자료는 고정해 둔다. P11은 그 시점의 게시 시도를 기록했다. 이후 GitHub의 공개 시각은 2026-12-21 19시 48분 15초 KST다. 기존 태그에 들어 있는 wheel은 아래 수정이 없는 판본이다. 이번 소스 후보의 기본값은 계속 direct/MLP다.

|감사 반례|수정한 동작|회귀 근거 (tests/ 아래)|
|---|---|---|
|현재 행의 NumPy 소유자를 통해 미래를 읽고 합법 마스크를 변경|관측 배열을 분리하고 원본 마스크를 유지한다. 단일 미래값과 공개 전 확률을 교란한다. 비유한 입력과 잘못된 스트림 이름은 거절한다.|test_boundary_repair.py|
|직렬화·쓰기 실패와 닫힌 원장에서 상태가 갈라짐|영수증·확률·키·가중치 검증 후 기록한다. 저널 오류가 나면 객체를 폐기한다. 완결 행의 손상과 압축 스냅숏 누락을 거절한다.|test_boundary_repair.py|
|부분 선택 뒤 밀집 실행에서 오정렬·브로드캐스트|요청 행과 실행 행, HR 표적 행을 구분한다. 빈 선택, 한 행, 일부, 전체의 손실과 역전파를 비교한다.|test_board_repair.py|
|배치 반올림으로 동률 승자가 달라짐|certified의 보증은 생략 행에 한정한다. 근접 동률의 재실행도 청구한다. strict는 불확실한 행이 있으면 기준 배치 전체를 계산한다.|test_board_repair.py|
|0차원과 길이 1 충돌, 반환값 변경이 캐시에 전파|변환 전 형상과 dtype을 묶고 가변 결과를 격리한다. 기대가치 계산(`information`, `backward`)의 지지집합 길이, 확률 합, 유한성도 검사한다(1.0.1rc1의 `backward`는 이를 검사하지 않고 잘라 썼다).|test_gate_repair.py|
|평가기 탈착 뒤 오래된 수를 반환|설정 세대와 모델 식별자를 반영하고 시간 제한 요청은 메모를 건너뛴다. 모드 덮어쓰기·비정수 좌표를 거절한다.|test_games_repair.py|
|0회 탐색의 불법 수, 재시도·대체의 예산 소실|루트 평가부터 기한을 공유하고 만료 시 합법수만 반환한다. 강제 한도를 지킬 수 없는 대체는 거절한다.|test_games_repair.py|
|표본 제한 뒤 5 ms를 2 ms로 집계|전체 누적과 표본 분위수를 분리하고 중첩의 배타 시간을 기록한다. 유실된 초과 횟수는 미상으로 남긴다.|test_gate_repair.py|
|철회 후 일반 유료 복원 지속|전환 블록부터 복원기를 호출하지 않는다. 무작위 재평가의 비용·표본·오류 예산은 별도 기록한다.|test_gate_repair.py, test_reentry.py|
|2개 시드와 다른 잠금으로도 등록 판정|v1.0.0 판정은 고정 프로토콜·설계·원자료 해시와 완전 행렬을 검증한다. 새 실험에는 새 등록이 필요하다.|test_study_repair.py, test_production_records.py|
|P7 순수 정책 평가 0, P8 호출 단위, 과제별 문구|옛 0은 미계측으로 읽고 새 평가 호출을 센다. 메모와 서버 호출의 제약을 검사한다. 양 언어·배포 설명의 과제별 수치를 원자료 요약과 대조한다.|test_study_repair.py, test_production_records.py|

## 관측과 복구의 한계

관측 격리는 신뢰하는 시뮬레이터 소유자를 전제한다. 사용자 콜백이 별도로 획득한 외부 참조까지 봉쇄하지 않는다. 원장은 단일 작성자용이다. 동기화 실패 직전의 완결 레코드는 살아 있을 수 있으므로 디스크를 복구한 뒤 `state()`의 `open`(문자열 키)과 `next`로 상태를 확인한 다음 재시도한다(별도 영수증 상태 조회 API는 없다. `open`에 없고 `next` 미만이면 닫힌 상태이며 재시도 시 `closed` 또는 `duplicate`를 반환한다. `sync=False`면 확인된 꼬리가 유실되어 영수증 번호가 다시 발급될 수 있다). 예전 압축 헤더에서 스냅숏 전체가 없어진 경우나 외부 기준 없이 정상 접미열 전체를 잃은 경우는 식별하기 어렵다. 최적화기와의 원자적 복구는 별도 검증이 필요하다.

strict는 결정적 평가와 같은 입력 배치를 전제한다. 인증된 행의 로짓까지 같다는 뜻은 없다. 진행 중인 원자적 평가를 중단할 수 없는 PUCT 시간은 소프트 한도다. Quartz 외부에서 알림 없이 모델을 바꾸면 캐시 적중 시점에 감지할 수 없으므로 새 세대로 재구성하거나 매번 검증해야 한다.

## 비용과 재진입

과거 제한시간 설계 자료에서 guard의 철회 표시 뒤 유료 호출은 두 신경망 형식을 합해 95회(mlp 61, full 34, 모두 mux)였고, 각 스트림의 첫 철회 블록을 제외하면 52회(33, 19)였다. 이 관측을 새 구현의 측정치로 재사용하지 않는다. 과거 정책 전체를 재학습할 때는 원 태그에 고정한다. 고정 학습량의 direct3 비교는 적합당 갱신을 12회에서 36회로 늘렸다(적합은 스트림당 15회로 같고 총시간은 맞추지 않았다). 메모의 fresh 대비 유료 호출 비율(제한시간 설계, mlp, 스트림당 평균의 비)은 mixed에서 21.44–41.78%, mux에서 82.34–98.81%다. 호출 수만으로 시간 이득을 도출할 수 없다.

실험용 `clipr_net.reentry.GuardReentry`는 철회 후 서로 겹치지 않는 미래 구간을 사전 지정한다. 각 tick에서 두 행동을 먼저 정하고 독립 공정 동전 $T$로 하나만 실행한다. 지연된 정오 $Y$에 대해 두 행동이 다르면 $X=(2T-1)(2Y-1)$, 같으면 $X=0$이다. 사전 정보로 조건화하면 평균은 후보와 직접 행동의 성공률 차이다. $X$의 범위 폭은 2다. 구간 $e$와 발행순 완결 접두열 $n$에 $\alpha/[e(e+1)n(n+1)]$을 배정하면 조건부 Hoeffding 경계와 합집합 상계로 동시 하한을 얻는다.

$$
L_{e,n}=\bar X_n-\sqrt{2\log(e(e+1)n(n+1)/\alpha)/n}-c_{run}-c_{audit}.
$$

비용은 판독당 성공확률 단위로 미리 환산한다. `begin → issue → observe → finish`를 한 소유자에서 수행하고 완결 구간에서만 양수 하한을 새 시험의 근거로 쓴다. 중단한 구간에도 오류 예산이 소모된다. 원시 `reset_guard`는 신뢰하는 호출자용 저수준 인터페이스다. 제어기 재시작을 넘어선 통산 오류 보증, 외부 기한·비용의 정직성 및 재진입 후 미래 이득은 이 경계만으로 보장되지 않는다.

## 재현

저장소 루트의 호환 환경에서 실제 서버 경로를 QUARTZ_BIN으로 설정한다. 태그의 원자료를 덮어쓰지 않는다.

```bash
sha256sum --quiet -c SHA256SUMS
python -m pytest -q -p no:cacheprovider $(git ls-files 'tests/test*.py')
clipr check
python studies/joint/screen.py
python tools/check_roadmap.py --done
```

RC의 설치·수치 검증은 해당 소스 커밋과 빌드 영수증으로 식별한다. 저장소 전용 연구 자료는 wheel에 포함하지 않는다.

## 1.0.1rc2 후보 정오표 (R02: 관측 경계와 지연 원장)

소스 버전은 R05 재빌드 전까지 `1.0.1rc1`을 유지하고 기본값은 계속 `direct`/`mlp`다. 이 절은 R02에서 확인된 13건과 F1(`TapeEnvironment` 판독 후 종료 계약)만 기록한다. 검증 증거는 `production/evidence/R02/replay.json`(`clipr-net/r02-replay/1`, SHA-256 `86a00a07a7877c10646780a007828395bcee4db12195b48cb00438c42c68fea7`, 10/10 기준 PASS)과 `tests/test_boundary_repair.py`, `tests/test_r02_replay.py`다.

### 확정 발견 13건과 F1 수정 요약

|ID|문제 요약|수정한 동작 (HEAD `98b1b38` 기준)|
|---|---|---|
|D1-01|`leak_check`의 고정 끝점 반전(`_perturb_future`)이 `+1` 개수 패리티, `\|sum\|` 등 불변 미래 의존을 놓침|같은 교란 집합에 대해 Pass A(기존 고정 반전, 비트 동일)와 Pass B(독립 무작위 재추출, 시드 `[seed, t, 1]`, 미래 합법 집합 포함)를 모두 실행한다. `report`는 1회 재실행 기준 교란 수다.|
|D1-03|`population`에 `U+001F`가 포함되면 `decision_hash` 충돌 발생|`check_choice`는 비문자열·빈 문자열·`U+001F` 포함 `population`을, `decision_hash`는 비문자열·`U+001F` 포함 `population`을 `ContractError`로 거절한다. 정상 해시는 변하지 않는다.|
|D1-05|`BlockTableController`가 잘못된 형상·float·bool 테이블과 호출자 배열 앨리어싱을 허용|블록 경계에서 형상 `(64,)`, bool 제외 정수 dtype(`iu`), 범위 `0..4`를 검증(실패 시 `ContractError`)하고 독립 `int64` 사본을 보관한다.|
|D1-06|사용 오류가 `ContractError`가 아닌 다른 예외를 내거나 거대 시드가 조용히 폴백됨|`StreamContract(actions, delay)`, `run_stream(ticks)`, `stream.learner(steps)`, `stream.run(blocks)`는 `bool`을 거절한다. `sixbit.tapes`/`environment`는 bool 제외 정수 `seed >= 0`, `blocks >= 1`을 요구한다. `stream.learner`/`run`은 `seed <= MAX_SEED (18446744073709551)`로 제한한다. `run_stream`의 `read` 반환값은 0차원 `0` 또는 `1`만 허용한다.|
|D1-10|`Ledger.issue`가 `population`·`model`을 `str()`로 강제 변환|`population`은 빈 문자열이 아닌 `str`, `model`은 `str`만 허용하며 거절 시 상태를 바꾸지 않고 작성자를 유지한다.|
|D2-01|`10**5000` 등 거대 정수가 쓰기 구간에서 실패해 `_failed`를 오염시키거나 메모리 원장 `digest()`를 깨뜨림|`tick`, `delay`, `action`, 영수증 `generation`/`issue`, `lifetime`, `capacity`를 `2**63 - 1` 이하로 제한한다(`ContractError`). `_commit`은 상태 변경과 실패 구간 밖에서 먼저 직렬화해(`ContractError("record cannot be serialized")`) 호출자 오류로 `_failed`가 켜지지 않게 한다.|
|D2-03|버퍼링된 실패/오래된 저널 핸들이 닫힘·GC 시 복구된 저널을 덮어씀|`xb`/`ab`/`wb` 모두 `buffering=0`으로 열고 ASCII 인코딩된 단일 `write()` 길이를 검사한다(`OSError("short journal write")`). 실패·닫힘 핸들과 GC는 기록하지 않는다.|
|D2-05|`check_choice`가 역수가 발산하는 비정규 propensity(`1e-310`, `5e-324`)를 허용하고, `run_stream`이 `on_release`보다 `observe`를 먼저 호출|`check_choice`에서 `math.isfinite(1.0 / float(p))`를 요구하고, `run_stream`은 `on_release(fb)`를 `controller.observe(fb)`보다 먼저 호출한다. 기록 훅이 실패하면 제어기는 해당 피드백을 받지 못한다.|
|D2-07|`Ledger.check()`가 `assert`에 의존해 `python -O`에서 위조 스냅숏이 통과|`_violation()` 명시 검사로 전환해 `-O`에서도 `LedgerCorrupt("ledger invariant violated: ...")`를 발생시킨다(`AssertionError` → `LedgerCorrupt`). `recover`는 꼬리 절단 전에 `check()`를 수행해 거절 시 저널을 건드리지 않는다.|
|D2-08|`recover`/`_apply`가 알 수 없는 `op`를 `resolve` 분기로 처리하고 `AttributeError`·`KeyError`를 그대로 노출|`_OPS = ("issue", "resolve", "cancel", "sweep", "reset", "snapshot")` 화이트리스트를 검사하고 `_apply`의 미지 `op`는 `ValueError`를 낸다. `recover`는 파싱·검증·재재생의 모든 `Exception`을 `LedgerCorrupt(f"journal line {k}: {err}")`로 변환한다.|
|D2-09|`compact()`가 권한 비트(`0o644` → `0o600`)를 바꾸고 심볼릭 링크를 일반 파일로 교체|`os.path.realpath`로 대상 경로를 해소하고 `stat.S_IMODE` 권한을 `fchmod`/`chmod`로 유지한 뒤 `os.replace`로 대상을 교체한다. `sync=True`면 대상 부모 디렉터리를 fsync하고 원래 링크 경로를 `buffering=0`으로 다시 연다.|
|D2-10|`resolve`의 `bit`에 `bool`·`float`·`Decimal`·배열이 통과하고 생성자가 `bool` `lifetime`/`capacity`를 허용|`bit`은 bool 제외 `Integral` `0` 또는 `1`만 허용(`ContractError("a response carries one bit")`)하며, 생성자 `lifetime`/`capacity`는 bool 제외 `int`만 허용한다.|
|D2-11|생성자 실패가 0바이트 또는 헤더 전용 고아 파일을 남겨 재시도가 `FileExistsError`로 막힘|파일 생성 전에 모든 인자를 검증한다. 생성 후 헤더 쓰기나 fsync가 실패하면 `_discard`가 이 생성자가 만든 파일(`os.path.samestat` 확인)만 닫고 삭제한 뒤 원래 예외를 다시 던진다. 기존 파일은 그대로 `FileExistsError`다.|
|F1|판독이 시작된 뒤 실패·종료한 `TapeEnvironment`가 `context(t)`·`read(t)`·재실행을 계속 허용(외부에서 드라이버·원장을 우회)|첫 판독 전 종료·실패(`on_issue`·제어기 예외, tick 0 불법 선택, 0-tick 스트림)는 미판독(`_next == 0`) 및 재사용 가능 상태를 유지한다(`test_mask_and_context_isolation` 무변경). 최소 1회 판독(`_next > 0`) 후 `run_stream`이 반환·예외 종료되면 비공개 `_ended = True`로 닫고 이후 `context(t)`, `read(t, a)`(합법성 검사보다 먼저, `_next` 불변), 새 `run_stream`(0-tick 포함)을 기존 메시지의 `ContractError`로 거절한다. 사용자 정의 `Environment` 객체는 변경하지 않으며 공개 `end()`/`close()`/`ended` API는 추가하지 않는다.|

### 문서 결정과 설계 선택

* **D2-02 (기존 문구 정정)**: 별도 영수증 상태 조회 API가 없으므로 위 본문과 `docs/api.md`를 복구 후 `state()`(`open` 문자열 키, `next`) 기반 확인 절차로 고쳤다. 커밋 직후 압축 실패는 예외를 내더라도 레코드가 이미 반영되어 있을 수 있으며 재시도는 `closed`/`duplicate`를 돌려준다(`Feedback` 없음).
* **문서 보강만 수행(코드 무변경)**: D1-02(`leak_check`가 해제된 선택 셀의 법칙·균등난수를 보존하고 빈 체크포인트 목록은 `{}`를 반환함을 명시), D1-04(사용자 정의 환경의 `read`에서 합법성 재검사 권장), D1-09(`Receipt`가 `(scope, generation, issue)`이므로 라이브 원장당 고유 `scope` 사용), D2-04(`sync=False` 꼬리 유실 가능성).
* **기존 문서가 정확함(변경 없음)**: D1-08, D2-12, D2-13, D2-15, D6-01.
* **D2-08 재재생 필드 검증 미추가**: 1.0.0·1.0.1rc1 저널에는 새 명령 검사가 거절하는 값(예: 빈 `population`)이 있을 수 있어 기록 보존을 위해 필드별 재검증을 넣지 않는다. 해시 체인은 MAC이 아니므로 신뢰 소유자 모델 밖의 체인 재계산 위조는 범위 밖이다.
* **D1-03 길이 프레이밍 미채택**: 프레이밍은 모든 `decision_hash`를 바꿔 버전 간 동등성 비교를 깨므로 `U+001F` 거절을 택했다.
* **F1 옵션 B(B1=예) 채택**: 모든 스트림 종료 시 일괄 금지(옵션 A)는 `test_mask_and_context_isolation`이 단언하는 rc1 동작을 좁히고 동일 테이프로 새 환경을 만드는 것은 막지 못한다. 첫 판독 전 실패는 재사용 가능, 첫 판독 후는 종료로 닫는다. 단, `run_stream` 전 수동 판독은 `context(0)` 실패 뒤 종료되며, 기반 `_next` 갱신을 우회하는 서브클래스나 사설 속성 변조는 계약 밖이다.
* **함께 반영한 부분**: `D2-05`의 훅 순서(`on_release` → `observe`)와 `D1-05`의 테이블 앨리어싱은 검증자가 범위 밖으로 분류했으나, fail-closed·기록 일치 원칙에 따라 함께 수정했다. `world.py`는 D1-12가 반박되어 건드리지 않았다.
* **미조치 관찰 사항**: `Ledger(limit=None)`은 첫 명령에서 실패한다. `decision_hash`는 서로 다른 길이 프레이밍을 넣지 않는다(고정 길이 로그 비교만 전제).

### 후속 노드로 이관된 항목

|항목|대상 노드|
|---|---|
|`Policy.table`의 `x`, `y` 입력 미검증(D6-01) 및 철회·재진입 관련 정오표·수정|R04 (다음 웨이브)|
|행 정렬·비용·실행 계약 관련 정오표·수정|R03 (다음 웨이브)|
|버전 `1.0.1rc2` 상향과 배포 아티팩트 재빌드(`packages/v1.0.1rc1` 불일치로 현재 `tests/test_release_artifacts.py::test_release_files_are_built_from_this_tree`의 `contract.py` 실패 예상), 문서화된 `pytest` 명령과 `.venv` 내 구 `clipr-net 0.3.0` 가림(`PYTHONPATH=src` 필요), 새 QUARTZ 식별자 검증 기록, D3-02 문구 정정, 독립 설치·수치 재계산|R05|
|예산 상한(D7-001), 테스트 공백(D7-002), 연구 유보 사항(D7-003..D7-007)|J02|

### R02 회귀 검증 요약

* 회귀 우선(TDD): `tests/test_boundary_repair.py` + `tests/test_r02_replay.py`는 1731862에서 `84 failed, 43 passed`, 2700396(1차 시도)에서 `12 failed, 115 passed`, HEAD `98b1b38`에서 `127 passed`.
* 전체 추적 테스트(26개 파일, 375개, `PYTHONPATH=src` 및 `QUARTZ_BIN` 지정, CPU 전용): `1 failed, 374 passed, 26 subtests passed` — 유일한 실패는 예상된 `tests/test_release_artifacts.py::test_release_files_are_built_from_this_tree`(`contract.py`, R05 재빌드 대상).
* `tools/build_release.py --verify packages/v1.0.1rc1`: exit 0 (`812f722` 재빌드 대조).
* `tests/test_r02_replay.py --write` 재현 바이트 동일, `--check production/evidence/R02/replay.json` exit 0.

## 1.0.1rc2 후보 정오표 (R03: 행 정렬·비용·실행 계약과 QUARTZ/CUDA)

소스 버전은 R05 재빌드 전까지 `1.0.1rc1`을 유지하고 기본값은 계속 `direct`/`mlp`다. 이 절은 R03의 세 부분(R03-exec `b30a114`·`d7a67a9`, R03-quartz `def07a8`, R03-cost `b18d9e6`·`165dc38`)에서 해결한 Wave-1 및 GPU-G0(D8a/D8b/D8c) 항목과 동결 기록 선언을 정리한다. 검증 근거는 `production/nodes/R03.json`과 `tests/test_{board_repair,gate_repair,games_repair,search,r03_cost}.py`다.

### E8 정정 (`D3-02`): `gate.backward` 지지집합·확률성 검사

위 요약표 5행의 "기대가치 계산의 지지집합 길이도 검사한다"는 표현은 1.0.1rc1 시점에 `information`에만 해당했다. `1.0.1rc1`의 `gate.backward`는 길이가 어긋나거나 합이 1이 아니거나 NaN이 섞인 커널을 조용히 잘라 썼다. R03-exec(`b30a114`)는 `backward`에 지지집합 길이 일치, 확률 합(`_ROW_SUM_TOL = 1e-12`), 비음성 및 유한성 검사를 추가해 `ContractError`를 발생시키며, 정확한 `Fraction` 입력에는 오차 여유 없이 정확 검증을 유지한다.

### R03-exec (`b30a114`, `d7a67a9`): 실행·보드·게이트·캐시·재사용

|항목|문제 요약|수정한 동작|
|---|---|---|
|D3-01, D3-09|비유한 갱신 행의 폴백이 정상 행 기울기를 오염시키고 재시도 중 폴백 행 수를 중복 계수|비유한 행만 개별 분리해 재시도하며 최종 기준 행당 한 번만 `fallbacks`를 센다. 정상 배치는 비트 동일하다.|
|D3-07, D3-08|비관계형 `details["base"]`가 출력 로짓과 저장소를 공유하고 선택자 검사와 2차원 인덱스 거절을 우회|`aux["base"]`를 분리 복제하고 비관계형에도 동일한 선택자 검증과 2차원 인덱스 `ContractError` 거절을 적용한다.|
|D8a-05, D8a-12 (`board.py`)|CUDA 기본 설정에서 `CliprBoard`와의 기울기 동일성 불일치, 혼합 device/dtype 시 `RuntimeError` 노출|모듈 문서에 `torch.use_deterministic_algorithms(True)` 필수 조건을 명시하고(`cudnn.deterministic` 단독은 ALIN `gather` 역전파에서 불충분), `RelationalBoard.check`가 device/dtype 불일치를 `ContractError`로 거절한다.|
|`model.squash` (`d7a67a9`)|큰 유한 노름(`[1e19, 1e19]`)에서 float32 역전파가 오버플로·`0*inf` NaN을 발생|단위 스케일 `_Squash(torch.autograd.Function)` 역전파로 float64 대비 상대오차를 `3.0`에서 `4.153e-07`로 줄이고 `0..1e19` 구간 유한성을 확인했다(`H=1e20` 순전파 오버플로는 `RelationalBoard` 행 분리 폴백이 격리).|
|D3-02, D3-11, D3-05, D8a-09|`backward` 무검사 절단, 게이트 경계·`decision.radius` 비유한 입력 미거절, 문서 누락|`backward`·`call_probability`·`hoeffding_radius`·`decision.radius`를 fail-closed로 검증한다. `recover`의 무검사 전제와 `action`의 `float64` 동률 규칙(`np.vstack` 승격으로 `np.float32(0.6) > 0.6`, `np.float64(0.6) == 0.6`)을 문서화했다.|
|D3-04, D3-06, D3-10, D8a-03, D8a-04 (`cache.py`), D2-06|NaN·교차 device `_same` 실패, `state_key` 비정형 예외, `TransferReuse` 실패 전 상태 오염, `Bank.apply` 과거 틱·부분 변이|`_same`은 NaN 부분별 비교와 교차 device `False`를 반환하고 `state_key`는 `ContractError`로 감싼다. `ExactMemo`는 선택적 `device`/`dtype`/`precision` 바인딩·슬롯 분리와 `drop()` 안내를 제공한다. `TransferReuse.decide`는 `compute`/`_same` 성공 전까지 버전·모니터·퇴출을 미루며, `Bank.apply`는 단조 틱과 원자적 롤백을 보장한다.|

### R03-quartz (`def07a8`): QUARTZ 어댑터·탐색·게임

|항목|문제 요약|수정한 동작|
|---|---|---|
|D4-01, D4-03, D4-05, D4-06, D4-07, D4-09|실행 중 바이너리 교체·심볼릭 링크 재지정·cwd/PATH 위장, 다중 행 프레이밍, 메모 외 재시도, 비정수 행동·잘못된 `timeout`/`budget`/사전확률·미표기 `way` 허용|시작 시점 바이너리 SHA-256을 고정(`binary_changed`)하고 호출자 cwd 기준으로 경로를 해석하며 읽기 불가(`0o111`)는 `no_binary`로 거절한다. 요청당 정확히 1행 응답(`bad_response`), 메모 전용 재시도, `play_game` 엄격 정수 행동 검사(0차원 배열·텐서 스칼라 거절), `timeout` `(0, TIMEOUT_MAX]`·사전확률·예산의 사전 검증, 미표기 `observed_way -> None`(`way_mismatch`)을 적용한다.|
|D8b-01 (주요 결함)|외부 기한에서 `budget_reserve_us`를 빼고 IPC 여유를 0으로 두어 정상 응답을 폐기하고 서버를 종료|`TRANSPORT_SLACK_NS = 5_000_000`(5 ms)을 도입해 외부 기한을 `budget_us + 5 ms`로 잡고 `budget_reserve_us`를 차감하거나 재시도에 이중 가산하지 않는다. 실서버 RTX 3070 Ti `gomoku15_omok` `8000/1250`, `8000/0` 각 3/3 정상 응답(종료 0건).|
|D8b-02, D8b-03, D8b-05, D8b-07, D4-11, D4-12|워커 정지 유예, `configure_prod` 탈착·고착 응답, 캐시 적중의 `gpu` 표기, 대역 외 교체 시 `verify=0/1`, `NetEvaluator` `version` 신뢰|78.25 ms(`MANDATORY_ROOT_POLL_GRACE_NS173`) 정지 유예 초과 시 `QuartzUnavailable`로 종료해 재시도/대체가 돌지 않음을 명시하고, `configure_prod`의 생략/`None` 보존·`""`/`"none"` 탈착·`require_evaluator` 고착·요청 에코 응답, `observed_way`의 설정 표기 한계, `QuartzMemo` `verify=0/1` 동작과 `configure(clear_cache=True)` 필요성, `NetEvaluator` `version` 신뢰를 문서화했다.|
|D8a-12 (`search.py`)|CUDA 네트워크에서 `NetEvaluator` 기본 장치가 `"cpu"`로 남아 불일치 발생|`device=None`을 기본값으로 바꾸어 첫 파라미터 장치(파라미터 없으면 `"cpu"`)를 따른다.|

### R03-cost (`b18d9e6`, `165dc38`): 계측·시계·등록 검증

|항목|문제 요약|수정한 동작|
|---|---|---|
|D5-01, D5-05, D5-06, D5-08|잘못된 `rows`/`deadline_ms`/`percentile` `q`/`validate_streams`/`run_trial`/`trial`/`run.py` 인자를 묵인·강제 변환|모두 엄격 검증해 `ValueError`(CLI는 종료코드 2)로 거절하고 `Meter`의 LIFO/단일 진입과 경계 동기화의 wall 포함 규칙(D5-02, D5-07c)을 독스트링에 명시했다.|
|D5-03 (동결 기록 선언)|v1.0.0 고정 설계의 `seconds`는 CPU·wall 시계를 섞고 단일 적합 정책이 공유 스트림 총합을 기록|과거 동결 아카이브는 수정하지 않는다. 고정 설계의 `seconds`는 정책별 단일 비용 비교 수치로 해석하지 않는다.|
|D8a-02, D8c-05|`Meter(0)`·`peak_memory(0)`·`CUDA:0` 등이 CUDA를 조용히 누락하거나 지연 실패|`Meter`, `peak_memory`, `EventMeter`, `calibrate_overhead`가 장치 문자열을 생성 시점에 엄격 검증한다.|
|D8a-01, D8c-01..03, D8c-06..09, `165dc38`|기존 `Meter`가 CUDA 커널 대기와 스핀웨이트 CPU를 `sync`에 귀속하고 배경 스트림·누적 피크·중첩 동기화를 혼입|스트림 범위 `EventMeter`(최상위 진입만 `entry_sync`, CUDA Event, `cpu_submit_ms`/`cpu_sync_ms` 분리, `wall_over`/`gpu_over` 분리, 구간별 `reset_peak`)와 `calibrate_overhead`를 추가하고, `165dc38`에서 `entry_sync`를 `total_excl_wall_ms`에서 제외해 측정 구간 합이 최상위 `wall_ms`로 정확히 수렴하게 고쳤다. `studies/production/cost.py`는 `schema_version = 2`, 고정 호스트 버퍼 `copy`, 동기화 제거 `memo` `lookup_only`, `entry_sync` 유지, `cuda_peak_delta_bytes`를 기록하며 `NetEvaluator`는 `"network"`와 `"d2h"`를 분리한다.|
|D8a-06 (`search_check.py`), D8b-04|CUDA `search_check` 비결정성, `quartz_check` 사후 파일 해시 위장|`search_check.py`에 결정적 CUDA 알고리즘(`CUBLAS_WORKSPACE_CONFIG=:4096:8`)을 적용해 동일 시드 비트 동일성을 확보하고, `quartz_check.py`는 `configure`와 모든 이동 응답의 서버 보고 `evaluator_sha256`·`observer_sha256`·`weights_digest`를 대조한다.|

### 후속 노드로 이관된 항목

* **R05**: `NetEvaluator -> ExactMemo` `(device, dtype, precision)` 전달(D8a-04 `search.py` 부분), `release.py` 장치·정밀도 메타데이터(D8a-06·D8a-07), 통합 `tests/test_cuda.py`(D8a-10), `device-record.json` 반영(D8b-08·D8c-10), `1.0.1rc2` 버전 상향 및 `packages/v1.0.1rc1` 재빌드(현재 `tests/test_release_artifacts.py::test_release_files_are_built_from_this_tree`의 예상 실패 해소), `.venv` 구버전 `clipr-net 0.3.0` 정리.
* **G-phase / 별도 정리**: `studies/qgain/run_gain.py` 비지정 `torch.cuda.synchronize()`(D8c-09), `board.py` 암묵적 GPU→CPU 동기화 제거(D8a-08), ALIN `topk(2)` 동률 규칙(D8a-11), 동결 아카이브 재측정(`cost_cpu.json.xz`, `cost_cuda.json.xz`, `search_check.json.xz`, `quartz_check.json.xz`).
* **R03 검증 요약**: R03-exec(`d7a67a9`) 217/217 독립 검사 + CUDA 2/2 통과, R03-quartz(`def07a8`) 141/141(CUDA+실서버) + B8 1,895행 바이트 동일 + 실서버 GPU B10.5/B12/B14 통과, R03-cost(`165dc38`) `test_r03_cost.py` CPU 183/183(4 skip)·CUDA 187/187 통과 및 순차 CPU 스위트·`search_check`/`quartz_check --judge` 통과. 전체 스위트의 유일한 실패는 R05 재빌드 대기 중인 `rc1` 아티팩트 불일치다.

## 1.0.1rc2 후보 정오표 (R04: 철회와 재진입 분리 및 정확 기본 경보)

소스 버전은 R05 재빌드 전까지 `1.0.1rc1`을 유지하고 기본값은 계속 `direct`/`mlp`다. 이 절은 R04(소스 커밋 `f025ff4`)에서 해결한 `D3-03`, `D6-02`, `D6-03`, `D6-09` 증거·문서 보완과 `D6-05`·`D6-07` 문서 확인, 그리고 `D6-08`(RQ1) 범위 명확화를 기록한다. 기존 `tests/test_reentry.py`는 `1.0.1rc1` 기준선으로 변경하지 않고 유지하며, 검증 근거는 `tests/test_reentry.py`, `tests/test_r04_repair.py`, `tests/test_r04_audit_epochs.py`, `production/evidence/R04/audit_epochs.json`(`clipr-net/r04-audit-epochs/1`, SHA-256 `4b79cdd13a97427979d78d7403834f0b698d156aa2ec32e0c6e4b26f4a4aa64c`, 13/13 기준 PASS) 및 `production/nodes/R04.json`에 매핑된다.

### 수정 항목 요약 (`f025ff4`)

|항목|문제 요약|수정한 동작|
|---|---|---|
|D3-03|`MismatchMonitor` 기본 경보(`alarm=None`)가 부동소수점 뺄셈을 써서 `OverflowError`(예: `(0.01, 1e-16, 32)`, `(0.1, 0.05, 4096)`)와 오차(`(0.05, 0.05, 1)` → `2` vs `1`, `(0.1, 1e-16, 32)` → `23` vs `24`, `(0.01, 1e-15, 100)` → `18` vs `17`)를 발생시키고 `bool`/NumPy 정수 윈도가 오작동|`alarm=None`일 때 `bool` 제외 `numbers.Integral` `window`를 Python `int` `w`로 먼저 변환한다. `Fraction` 인자는 그대로 두고 그 외 수치는 `Fraction(repr(float(x)))`(최단 십진 반올림 왕복값, 예: `0.1 = 1/10`)로 읽은 뒤 `(0, 1)` 범위를 재검사한다. 기약 허용오차 분모의 비트 길이 `d = q.bit_length()`와 기약 `alpha` 분모 `den`에 대해 `w * d <= 131072` 및 `den.bit_length() <= 131072`를 만족할 때만 정수 상측 꼬리 점화(`theta = (num * pow(q, w)) // den`)로 정확한 최소 `c`를 구한다. 한도를 넘으면 `ContractError("alarm must be given explicitly ...")`를 낸다. 기본값 `(0.10, 0.05, 32)`의 경보 `7`과 허가 기준(`149` `probation`, `150` `licensed`)은 불변이다.|
|D6-02|`Policy._guard`가 `locked.boundary` 검증 전에 `self.total`·`self.mass`를 먼저 갱신해, `m < 6` 등 `ValueError`나 `bank.apply` 실패 후 재시도 시 대비값이 이중 합산됨(양수 대비 이중 합산은 철회를 늦추는 fail-open 방향)|`advantage`와 `boundary(cumulative, x.shape[1])`를 상태 갱신 전에 계산한다. `boundary`의 `ValueError`(`ContractError` 포함)는 `ContractError("guard probe block: ...")`로 감싸고, `self.total`·`self.mass`는 철회 시 또는 `self.bank.apply(...)` 성공 후에만 반영한다. 정상 호출의 부동소수점 연산과 순서는 비트 동일하다.|
|D6-03|`GuardReentry.finish()`가 고정 이름 `audit-{epoch}-{start}`만 사용해 이미 사용된 이름에서 `ContractError`를 내며 완결된 양수 구간이 열린 채 남고 `abort()`로만 닫힘|`finish()` 결과에 `next_scope`와 `refused`(기본 `None`)를 추가한다. 완결된 양수 구간에서는 `audit-{epoch}-{start}`, `.1`, `.2`, ... 중 미사용 첫 이름을 선택한다. `reset_guard`가 `ContractError`로 거절하면 예외를 다시 던지지 않고 `reset=False`, `refused=str(exc)`를 기록한다. 완결된 `finish()`는 어떤 결과든 항상 `_close(result)`로 구간을 정확히 한 번 닫는다. 미완결 구간은 그대로 `ContractError`를 내고 열린 상태를 유지한다.|
|D6-09 (a)|`production/evidence/R04/audit_epochs.json` 부재|결정적 생성기 `tests/test_r04_audit_epochs.py`(`--write`/`--check`)와 `production/evidence/R04/audit_epochs.json`(2회 재생성 바이트 동일, 13/13 기준 PASS)을 추가했다.|

### D3-03 기본 경보 크기 규칙과 의도된 축소 범위

`alarm=None` 경로의 허용 조건은 허용오차·윈도 범위가 아니라 **크기 규칙 `w * q.bit_length() <= 131072` 및 기약 `alpha` 분모 비트 길이 `<= 131072`**다. 조건 밖 입력은 명시적 `alarm`(무제한)으로 호출해야 한다. 기존 부동소수점 구현이 `OverflowError` 없이 정확한 값을 돌려주던 일부 입력이 이 규칙으로 의도적으로 거절된다.

* **십진 길이에 비해 작은 float 허용오차**: 세 자리 이하 소수(`0.009` 이하, 예: `(0.001, 0.05, 20000)` → `29`, `(0.005, 0.05, 16385)` → `98`, `(0.007, 0.05, 13108)` → `109`, `(1e-6, 0.05, 10000)` → `1`), 수백분의 일 이하 긴 소수(예: `(0.0123, 0.05, 9363)` → `134`, `(0.01234567, 0.05, 4855)` → `74`), `0.1` 미만의 16–17자리 소수(예: `(0.0012345678901234567, 0.05, 5000)` → `12`, `(1/11, 0.5, 2300)` → `210`).
* **`Fraction` 허용오차**: 기존 구현이 항을 정확한 `Fraction`으로 계산해 오버플로하지 않았으므로 모든 크기에서 한도 초과 입력이 거절된다(예: `(Fraction(1, 3**1000), 0.05, 83)` → `1`, `(Fraction(1, 2) + Fraction(1, 2**100), 0.05, 1298)` → `680`).
* **`alpha` 분모 제한**: float `alpha`는 기약 십진 분모가 최대 1076비트(`5e-324` 1074비트, `2.2250738585072014e-308` 1076비트)이므로 한도에 걸리지 않는다. 값과 무관하게 기약 분모가 `131072`비트를 넘는 `Fraction` `alpha`(예: `2^-131072` 미만 전체 및 `1/3 + 2^-131072` 등)만 거절된다.
* **십진 동률 기준**: `(0.01, 1e-16, 8)`처럼 `0.01^8 = 10^-16`인 십진 동률은 십진 정확 판독(`8`)과 이진 정확 판독(`9`)이 갈리며, 안전한 조기 철회 원칙에 따라 십진 정확값을 채택했다.

### `GuardReentry` 첫 활성화·재진입 검증 표 (`audit_epochs.json`)

아래 수치는 `guard` 정책(`seed=4`, `probes_per_arm=128`, 16개 이탈 문맥, `alpha=0.05`, `delay=2`, `audit_cost=0.02`, 구간 크기 `64`, 총 `339`블록)의 결정적 검증 결과다. **주의:** `docs/roadmap_v1.3.0_ko.md`의 "기존 상한 `log(20)/(0.4n)+0.05 <= 0.10`에는 150회가 필요하다"는 `MismatchMonitor`의 재사용 허가 기준(`149` `probation`, `150` `licensed`, 기본 경보 `7`, `lam=0.4`, `window=32`)을 뜻하며 `GuardReentry`의 표본 크기가 아니다.

* **철회 주기 (3회)**: 주기 1(`b1–3`), 주기 2(`b268–270`), 주기 3(`b337–339`) 모두 일반 유료 호출 `[1, 0, 0]`, 재구성 `[1, 0, 0]`, 대비 `[0.0, -0.15, -0.3]`, 3번째 블록에서 철회. 철회 중 일반 유료 호출 `0`, 재구성 `0`.
* **총계**: 감사 판독 `320`, 감사 비용 `6.4`, 누적 소비 `alpha_spent = 0.041666666667`, 동전 `T=1` 횟수 `166`(정확 양측 수준 0.001 구간 `[131, 189]` 안), 귀무 검정(`200`개 소유자 × 최대 `4`구간 = `800`구간) 오재진입 `0`(`reject_at = 22`).

|구간|시나리오|시작 범위|접두열/크기|응답|비용(`cost`+`audit`)|`lower_net`|결과|`next_scope`|거절 주입|
|---|---|---|---|---|---|---|---|---|---|
|1|`opposite_sign`|`initial`|`64/64`|`64`|`0.05+0.02`|`-1.682937`|`failed`|`None`|없음|
|2|`cost_only`|`initial`|`64/64`|`64`|`0.90+0.02`|`-0.560331`|`failed`|`None`|없음|
|3|`missing_bit`|`initial`|`40/64`|`63`|`0.05+0.02`|`+0.127408`|`censored`(`abort`)|`None`|지연 `1` (중간 양수 `fpp=29`에도 미완결 종료 거절)|
|4|`duplicates_then_pass`|`initial`|`64/64`|`64`|`0.05+0.02`|`+0.260935`|`reset`|`audit-4-202`|중복 `1`, 재발행 `1`, 오래된 티켓 `1`|
|5|`compound_reentry`|`audit-4-202`|`64/64`|`64`|`0.05+0.02`|`+0.251532`|`reset`|`audit-5-271`|오래된 티켓 `1`|

### 문서 확인 (`D6-05`, `D6-07`)

* **지연·누락·순서 불일치 비트(`D6-05`)**: `observe()`는 정확한 만료 틱(`ticket.due`)의 정수 `0`/`1`(`bool` 거절)만 허용한다. 누락·지연 비트가 있으면 구간이 미완결 상태로 남아 `finish()`가 `ContractError`를 내고 `abort()`로만 닫히며, 중단한 구간의 `epoch_alpha`와 예약 구간은 반환되지 않는다.
* **오류 예산 영속성과 난수 독립성(`D6-07`)**: 설계 시드(`seed`)는 환경이 예측하거나 알 수 없는 값이어야 한다. 단일 소유자·메모리 내 상태만 보장하며 재시작·포크·수동 `reset_guard`는 통산 오류 보증을 우회한다.

### RQ1 (`D6-08`): `licensed` 철회 범위 설명 (비차단 연구자 질의)

`CHANGELOG.md`의 `1.0.1rc1` 항목("Stop paid work on withdrawal")은 **`guard`** 정책에 대한 설명이다(`GuardReentry` 감사는 별도 계수기로만 기록). 반면 `licensed` 정책의 철회는 `TransferReuse`의 버전 간 재사용 허가만 거두며, 살아 있는 이전 버전 항목을 차단한 뒤 각 요청마다 `compute()`(즉 `fresh`와 같은 유료 복원)를 새로 호출한다(`relicense="never"`이면 재감사 없이 흡수 상태). `licensed`를 직접 표 폴백(`0`회 유료 호출)으로 바꾸면 동결된 v1.0.0 등록 결과(`confirm_fixed.json`의 `mixed/licensed/mlp` 철회 88개 스트림)가 재현되지 않고 `cache.py` 범위 밖이므로, R04는 **선택지 (a)**(현행 동작 유지, 문서에 범위 명시)를 기본으로 유지했다.

* **열린 질의 (RQ1, 비차단)**: `licensed`의 재사용 허가 철회 시 일반 유료 호출도 `0`으로 만들지 여부 — **(a)** 현행 유지 및 범위 문서화(현재 기본), **(b)** 후속 노드에 직접 폴백을 갖는 별도 선택형 연구 정책을 신규 등록, **(c)** `licensed` 자체 변경(재등록 필요, v1.0.0 기록 재현 불가).

### 후속 노드로 이관된 항목 및 검증 요약

* **R05 이관**: `D6-09 (d)`(`release.RESEARCH` 항목, `__init__` 모듈 목록, `tools/check_roadmap.py`의 증거 파일 검사), 아주 작은 `Fraction` `alpha`(`<= 2^-1024`)에서 `MismatchMonitor.upper()`가 `math.log(1/alpha)` 변환으로 `OverflowError`를 내는 기존 결함(R04 이전부터 존재), `D8a-03` `TransferReuse` 교차 장치 CUDA 검증(`tests/test_cuda.py`), `1.0.1rc2` 버전 상향 및 배포 아티팩트 재빌드(`packages/v1.0.1rc1`의 `board.py` 불일치 해소).
* **R04 검증 요약**: 회귀 우선 검증에서 `tests/test_r04_repair.py`는 기준선 `23aae74`에서 `23 failed, 6 passed`, `f025ff4`에서 `29 passed`(`1.79s`). 독립 검증 `93/93 PASS`(T1 55/55, T2 5/5, T3 8/8, T4 5/5, T5 15/15, `TransferReuse` CPU 5/5), `poc06` 이진 오라클 불일치 `64 -> 1`(십진 동률 `(0.01, 1e-16, 8)`), `D3-03` 112점 십진 격자 불일치 `0/112`, D6 PoC 6/6 동일, T1 경계 5건 단독 3회 타이밍 `0.2623–0.6501s`(`< 2.0s`), `np.int64(2**62)` 거절 `0.000071–0.000079s`(`< 10.0s`). 추적 CPU 전체 29개 모듈: `689 passed, 7 skipped, 26 subtests passed, 1 warning, 1 expected pre-R05 failed`(`test_release_files_are_built_from_this_tree`, `board.py`). CUDA 교차 장치 실패 경로는 CPU 전용 실행(`CUDA_VISIBLE_DEVICES=''`)으로 미실행.
