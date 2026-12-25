# CLIPR-Net 1.0.0 요약

관측 격리·원장·복원 손실·캐시·시간 계측의 알려진 예외는 연계된 [정오표](corrections_ko.md)를 따른다. 아래 결과는 첫 정식 배포판의 기록이다. 0.3.0의 연구 코드를 검사된 인터페이스로 감싸고, 자료가 생기기 전에 등록한 비교 실험의 결과로 기본값을 정했다. 영어 전문은 [release_1.0.0.md](release_1.0.0.md), 실험 기록은 [studies/production/README.md](../studies/production/README.md)에 있다.

## 판정

선택적 게이트는 기본값이 아니다.

등록한 비교는 새 시드 128개(9001–9128)를 같은 CPU 시간 예산에서 실행했다. 주 과제(`mixed`)에서 게이트(`guard/mlp`)는 값싼 점수만 쓰는 대조(`proxy/mlp`)보다 0.035점 낮았다(95 % 구간 [−0.054, −0.015], 우월성 단측 검정 p = 0.9997). 둘째 과제(`mux`)에서는 직접 표(`direct/mlp`)보다 1.083점 낮았고([−1.165, −1.000]) 허용 한계 0.25점을 크게 벗어났다. 미리 정한 규칙에 따라 기본값은 다층 퍼셉트론의 직접 표이며, 게이트와 재사용 정책은 모두 명시적으로 요청해야 하는 연구 기능이다.

같은 실험의 다른 결과는 다음과 같다.

* 두 과제 모두에서 직접 표를 이기는 대안은 없었다.
* 고정 갱신 실험에서 직접망의 적합당 갱신을 12회에서 36회로 늘린 비교(적합은 두 경우 모두 스트림당 15회, 갱신은 스트림당 180회와 540회)는 3–4점 규모다. 총시간은 동일하게 맞추지 않았다.
* 유료 응답의 재사용은 같은 시간 예산에서 중립이다. 새로 계산한 경우와 0.25점 이내로 같고, 과제별 fresh 대비 유료 호출 비율은 mixed 21–42 %, mux 82–99 %다.
* P7 순수 정책의 과거 평가 호출 수 0은 미계측이다. 1.0.0에서 철회한 뒤에도 복원 비용이 발생했다. 아래 기록은 당시 판본에 한정한다.
* 재적합을 넘는 재사용 허가는 어느 스트림에서도 성립하지 않았다.
* 관계형 신경망은 같은 갱신 횟수에서도, 같은 시간에서도 퍼셉트론보다 낮았다.

## 지원 범위

"지원"은 인터페이스가 안정적이고 명시한 성질을 검증했다는 뜻이다. 그 기능이 학습기를 낫게 한다는 주장이 아니다.

| 모듈 | 지원 내용 | 근거 |
|---|---|---|
| `contract` | 정보 경계를 강제하는 틱 스트림과 반사실 누출 검사 | P1 |
| `ledger` | 만료·재설정 세대·충돌 복구를 갖춘 정확히 한 번 반영 장부 | P2 |
| `board` | 직접 경로와 행별로 생략할 수 있는 관계 가지. 행 생략만 수학적으로 인증한다. 계산된 행은 동률 주변에서 배치 반올림의 영향을 받는다 | P3 |
| `gate`, `cache` | 결정 가치의 정확 산술, 불일치 감시, 동일 출력의 정확 메모 | P4 |
| `cost` | 선택 실행의 구간별 계측 | P5 |
| `stream`, `policies` | 6비트 스트림 실행기. 기본값 `direct`, `mlp` | P6 |
| `games`, `search` | 게임 인터페이스와 평가를 메모하는 결정적 PUCT. 8칸 고리와 틱택토에서 검증 | P7 |
| `quartz` | QUARTZ 서버(API 1.x) 클라이언트. `tictactoe` 레인, 방식 `direct`·`cpu`·`gpu`·`both`. 서버 1.3.0, Linux에서 검증 | P8 |

연구 기능(요청해야 동작): 기본값 외의 스트림 정책 9종, `mlp` 외의 신경망 형식, 모델 판 사이의 재사용(`cache.TransferReuse`), 속도 향상 수단으로서의 선택 실행.

지원하지 않음: `tictactoe` 외의 QUARTZ 레인, 서버 1.3.0·API 1.1 외의 판, Linux x86-64 외의 플랫폼(시험하지 않음), 프로세서나 PyTorch 빌드가 다른 호스트에서의 비트 단위 재적합, 대국 강도나 선택적 복원의 일반적 우위에 대한 주장.

## 설치와 확인

```bash
python -m pip install clipr_net-1.0.0-py3-none-any.whl
clipr check                                  # 설치본 점검 10항목, 실패 시 종료 상태 1
clipr stream                                 # 기본값으로 스트림 하나
clipr stream --policy guard --research       # 연구 기능은 요청해야 실행
```

## 판정 재현

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/production/audit.py studies/production/confirm_capped.xz --design studies/production/design.json --board \
  | cmp - studies/production/confirm_capped.json
python studies/production/search_check.py --judge studies/production/search_check.json.xz
python studies/production/quartz_check.py --judge studies/production/quartz_check.json.xz
```

## 알려진 한계

* 합성 스트림 한 계열, 과제 두 개, 호스트 한 대. 시간 예산 설계는 다른 작업과 공유한 기계의 CPU 시간으로 잰 것이다.
* 탐색과 QUARTZ 점검은 작은 완전해 게임인 틱택토를 쓴다.
* QUARTZ GPU 평가기를 붙이면 수천 요청에 한 번꼴로 `evaluator_call_failed` 오류가 났고, 다시 보내면 정상 응답했다. 클라이언트는 기본적으로 오류를 그대로 전달한다.
* 그 평가기를 쓰면 서버의 응답이 판만이 아니라 요청의 수순에도 의존한다. 메모는 판 요청만 저장하고 요청 전체를 키로 쓴다.
* 패키지 레지스트리에는 게시하지 않았다.
* 짝차가 모두 0인 대비는 t = 0, 양측 p = 1로 보고하고 Holm 묶음에 넣는다. 빼면 일부 보정값이 낮아지지만 등록한 판정은 바뀌지 않는다.
* 고정한 프로토콜의 정오 사항: 시드 8611은 예비 범위와 개발용 시드 목록에 함께 적혀 있다. 이 시드는 예비 실험에 들어 있으며, 빼면 계획한 표본 크기는 128개가 아니라 160개였을 것이다. 확인용 시드는 두 집합과 겹치지 않는다.

독립 감사(P10)가 원시 기록에서 이 배포판의 수치를 다시 계산했고 필수 조건을 모두 확인했다. 감사 스크립트, 출력, 보고서는 [studies/production/audit](../studies/production/audit/README.md)에 있다.

## 0.3.0으로 되돌리기

```bash
python -m pip install --force-reinstall --no-deps packages/v0.3.0/clipr_net-0.3.0-py3-none-any.whl
```

태그 `v0.3.0`은 그대로이며 1.0.0은 0.3.0의 연구 모듈 여섯 개(`decision`, `world`, `experiment`, `locked`, `reuse`, `model`)를 한 줄도 바꾸지 않았다. 자세한 내용은 [migration.md](migration.md)에 있다.
