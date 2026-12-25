# CLIPR-Net v1.0.0 감사 정오표와 1.0.1rc1의 계약

2026-12-21 · [공개 영수증](../production/publication.json) · [교정한 배포 설명](../production/v1.0.0_corrected.md) · [연구 계획](roadmap_v1.3.0_ko.md)

v1.0.0의 태그, 빌드, P0–P11, 사전 등록과 원자료는 고정해 둔다. P11은 그 시점의 게시 시도를 기록했다. 이후 GitHub의 공개 시각은 2026-12-21 19시 48분 15초 KST다. 기존 태그에 들어 있는 wheel은 아래 수정이 없는 판본이다. 이번 소스 후보의 기본값은 계속 direct/MLP다.

|감사 반례|수정한 동작|회귀 근거 (tests/ 아래)|
|---|---|---|
|현재 행의 NumPy 소유자를 통해 미래를 읽고 합법 마스크를 변경|관측 배열을 분리하고 원본 마스크를 유지한다. 단일 미래값과 공개 전 확률을 교란한다. 비유한 입력과 잘못된 스트림 이름은 거절한다.|test_boundary_repair.py|
|직렬화·쓰기 실패와 닫힌 원장에서 상태가 갈라짐|영수증·확률·키·가중치 검증 후 기록한다. 저널 오류가 나면 객체를 폐기한다. 완결 행의 손상과 압축 스냅숏 누락을 거절한다.|test_boundary_repair.py|
|부분 선택 뒤 밀집 실행에서 오정렬·브로드캐스트|요청 행과 실행 행, HR 표적 행을 구분한다. 빈 선택, 한 행, 일부, 전체의 손실과 역전파를 비교한다.|test_board_repair.py|
|배치 반올림으로 동률 승자가 달라짐|certified의 보증은 생략 행에 한정한다. 근접 동률의 재실행도 청구한다. strict는 불확실한 행이 있으면 기준 배치 전체를 계산한다.|test_board_repair.py|
|0차원과 길이 1 충돌, 반환값 변경이 캐시에 전파|변환 전 형상과 dtype을 묶고 가변 결과를 격리한다. 기대가치 계산의 지지집합 길이도 검사한다.|test_gate_repair.py|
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

과거 제한시간 자료에서 철회 표시 뒤 유료 호출은 95회였고 각 스트림의 첫 철회 블록을 제외하면 52회였다. 이 관측을 새 구현의 측정치로 재사용하지 않는다. 과거 정책 전체를 재학습할 때는 원 태그에 고정한다. 고정 학습량의 direct3 비교는 12회에서 36회로 갱신을 늘렸다. 메모의 fresh 대비 호출 비율은 mixed에서 21.44–41.78%, mux에서 82.34–98.81%다. 호출 수만으로 시간 이득을 도출할 수 없다.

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
