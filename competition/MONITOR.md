# Can a robot catch a reversal without an alert?

A detector calibrated on healthy motion prevented all 87 falls in 720 matched five-second simulations. It also intervened once on a healthy robot. In a longer test, an unnecessary correction made a healthy robot fall. In another test, it acted on the ankle before a hip error appeared.

These are experiments with a numerical monitor. Inkling writes controller edits before a walk. It has no role in the live decision. The [alert study](DIAGNOSIS.md) gives the solver a starting time. Here neither detector knows when to start looking.

## What changed

At 50 Hz the monitor sees angles relative to the standing pose, reported angular velocities and requested angle offsets for all 12 joints. Each walk contains at most one persistent sign error. A motor error reverses an angle offset before the servo. A sensor error reverses the speed reading delivered to the walking policy and monitor. The 500 Hz servo still gets accurate feedback. The simulation leaves the mechanics and motor torques under the original servo's control.

Both detectors start at the first reading. They can make one decision. On the next control tick the simulator compensates by changing the sign of the selected channel for the rest of the walk. A false call has the same consequences as a correct one.

## Why watch the whole leg?

At startup a healthy joint can move away from its target. The first detector uses the [direction rule](DIAGNOSIS.md#what-the-solver-sees) and requires eight consecutive windows to agree. The windows overlap. Its earliest decision at 0.48 seconds uses only 24 distinct observations. In an initial set of 360 walks it prevented 35 falls and induced 22. Nineteen of the 22 followed calls before any sign of the fault was observable.

The second detector learns how the leg usually responds. During 32 healthy calibration walks we perturb the target of each joint independently by Gaussian noise with standard deviation 0.03 radians. We use 7,968 pairs of adjacent observations to fit one linear predictor. The inputs are the current velocities and the differences between requested and measured angles. The outputs are all 12 velocities one tick later.

At every tick, the monitor compares two explanations of the measured motion. Did the leg respond to the command sent, or does reversing just one joint's command give a better prediction? It also checks whether the change in each angle agrees with the reported speed. The scores accumulate separately for each joint and error type.

- Each candidate motor reversal gives a different prediction error across the leg. Use the covariance of healthy residuals to measure its squared Mahalanobis distance `d²`. The cost is `6.5 log(1 + d²)`. This reduces the influence of large errors at impact.
- Divide each angle difference by 20 ms and compare it with the average of the two reported speeds. Divide the discrepancy by its healthy standard deviation to get `z` and charge `log(1 + z²)`. Reverse both speed readings for the alternative.
- Each score starts at zero. Add normal cost minus alternative cost minus 0.1, with a floor of zero. The thresholds are 24 for a motor and 8 for a speed reading. Act once the largest ratio of score to threshold reaches one. These ratios have no probability interpretation.

Only healthy data entered the fit. The detector design and thresholds used 90 earlier labeled examples, including the 72 cases from the alert study. The earlier 360 results motivated the new method. We fixed the new procedure before the two comparisons below. They compare complete systems with different calibration and decision rules.

## Fresh walks

The first experiment has 240 reversals of each type and 240 healthy controls. Onsets range from 0.80 to 3.18 seconds. The second has 120 per group, onsets from 0.02 to 2.40 seconds and independent Gaussian noise added only to both monitors' copies. The noise standard deviations are 0.001 radians and 0.05 radians per second. Timing and noise change together.

| Setting | Detector | Falls | Prevented | Induced | Faults identified | False calls on healthy walks | Walks passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original signals | Off | 87 | | | | | 610/720 |
| Original signals | Direction | 74 | 70 | 57 | 420/480 | 21/240 | 639/720 |
| Original signals | Prediction | 0 | 87 | 0 | 480/480 | 1/240 | 720/720 |
| Earlier onsets and noise | Off | 47 | | | | | 297/360 |
| Earlier onsets and noise | Direction | 19 | 42 | 14 | 225/240 | 7/120 | 336/360 |
| Earlier onsets and noise | Prediction | 0 | 47 | 0 | 240/240 | 0/120 | 360/360 |

A fall means the pelvis drops below 0.5 m. A pass also requires at least 90% of the distance of the healthy twin. All untreated falls followed motor target reversals. The clean comparison estimates a reduction in fall rate of 12.08 percentage points. Its 95% interval spans 11.11 to 13.06 points, resampling whole paired walks within each fault label and the healthy group 10,000 times with seed 0.

The median time to correction among correctly diagnosed faults was 100 ms in each set. That measures simulated motion from onset until compensation. Sixteen clean and 17 noisy corrections took more than 340 ms. On clean seed 881037 the left ankle pitch target reversed at 0.86 seconds. The detector called it at 0.96 seconds and acted at 0.98. The untreated robot fell at 2.84 seconds. Only two of 20 left ankle pitch reversals led to an untreated fall.

On healthy seed 881116 the detector reversed a left knee target at 0.38 seconds. The robot stayed up but covered 2.150 m instead of 2.259 m. The 95% Wilson interval for the healthy false call rate is 0.07% to 2.32% per five-second walk.

## Could it make a healthy robot fall?

Yes. We left the detector frozen and tested 120 fresh starts at each of three commanded speeds. All 360 untreated walks lasted the full minute. At 0.25 m/s, seed 982049, the detector blamed the right ankle pitch at 0.52 seconds and reversed the target at 0.54. The robot fell at 1.68 seconds. Its healthy twin walked 13.66 m. The other 359 runs had no calls. We saw no new alarms after the first five seconds.

| Requested speed | False calls | Falls caused | 95% Wilson interval for calls per walk |
| --- | ---: | ---: | ---: |
| 0.25 m/s | 1/120 | 1 | 0.15% to 4.57% |
| 0.50 m/s | 0/120 | 0 | 0% to 3.10% |
| 0.75 m/s | 0/120 | 0 | 0% to 3.10% |

The three rows reuse the same starting states. One event cannot establish that slower walking increases risk. It does show the cost of applying a permanent correction on a single decision.

## Should the robot double-check?

We tried moving the suspect joint briefly to see which way it responded. In 90 earlier simulations this test missed one rescue. Holding the command steady for a test also changed a moving controller's request by as much as 0.405 radians, even though the test pulses were only 0.03 radians. We dropped that approach.

Instead, after a motor alarm, watch four fresh transitions. If the evidence still favors reversal, act. Otherwise discard the alarm, reset the scores and keep watching. A proposal at tick `p` uses observations from `p+1` through `p+5` for this check. Sum the four changes in cost for that joint, subtract 0.1 per transition and require a positive total. The correction at `p+6` adds 100 ms to the original delay. A waiting control adds the same delay and always accepts the first alarm. All three rules still act immediately on velocity alarms.

We fixed these rules before testing 1,800 new healthy starts at each of three speeds for five seconds. Each speed uses the same starts. The first 360 at each speed also get a separate trial with a motor target reversal, 30 per joint. Those trials share onsets from 0.02 through 2.40 seconds across speeds. These tests have no added measurement noise.

| Speed | Rule | Healthy interventions / 1,800 | Healthy falls | Falls with a fault / 360 | Correct repairs / 360 | Walks passed with a fault / 360 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 m/s | Immediate | 8 | 5 | 2 | 358 | 358 |
| | Wait | 8 | 7 | 2 | 358 | 355 |
| | Confirm | 0 | 0 | 0 | 360 | 357 |
| 0.50 m/s | Immediate | 2 | 0 | 0 | 360 | 360 |
| | Wait | 2 | 0 | 0 | 360 | 358 |
| | Confirm | 0 | 0 | 0 | 360 | 358 |
| 0.75 m/s | Immediate | 0 | 0 | 0 | 354 | 360 |
| | Wait | 0 | 0 | 1 | 354 | 357 |
| | Confirm | 0 | 0 | 2 | 320 | 356 |

All untouched healthy controls walked. With a fault and no intervention, 120, 145 and 161 fell in order of increasing speed. A correct repair means the monitor identified the right joint and type after the reversal could affect measurements and applied compensation. A robot can still fall if a correct repair comes too late.

Confirmation avoided every healthy intervention here. The 95% Wilson upper bound on a false call is 0.213% per five-second walk at each speed. The extra time had a cost. At the fastest speed, seed 1025204 fell with either delay. On seed 1025117, confirmation rejected a correct diagnosis and eventually made it again. It corrected the hip at 2.22 seconds, 0.44 seconds after the immediate rule. The robot fell at 3.14 seconds. The experiment gives no single best rule for every speed.

## Can it tell a shove from a broken motor?

A push changes several joints at once. The 50 Hz detector sometimes explains this motion by blaming a healthy ankle. We applied a sideways force at the pelvis for 100 ms on each of 120 fresh starts, repeating each start with no force and two magnitudes. We specify the push by impulse divided by whole-body mass. Its actual effect depends on how the feet contact the floor. No motor was reversed.

| Impulse / mass | False interventions, immediate | False interventions, confirmed | Falls without action | Falls with immediate action | Falls with confirmation |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 0 | 0 | 0 |
| 0.2 m/s | 40 | 27 | 0 | 0 | 0 |
| 0.4 m/s | 58 | 45 | 1 | 7 | 1 |

At the higher force, six robots that stayed upright without help fell after an immediate correction. At 2.10 s on seed 1146027 the detector blamed the right ankle roll. It reversed the joint at 2.12 s. The robot fell at 2.92 s. Confirmation rejected this alarm at 2.20 s, but its 45 wrong interventions on other starts show why counting falls alone misses a problem.

### What happened when the command changed?

The motors get a new target every 20 ms. We measured joint speed 2 ms before, at and 2 ms after each update. A change in target should leave a corresponding change in acceleration. A sustained push can move the robot a long way while contributing little to that particular change.

The [new rule](../agentmimic_tasks/diagnosis/edge_model.py) predicts `v_after − 2 v_at + v_before` from the change in requested offsets. It fits the same 32 healthy calibration walks. For each motor, it considers a reversal starting at this command or a reversal already present on the previous command. It keeps the better cumulative score, subtracts 0.1 and floors it at zero. The evidence cost and threshold 24 are the same as for the earlier motor check. It can change one sign at the next command, 18 ms after the last speed sample.

We checked this idea on earlier recordings and fixed the rule before 120 new starts. Each start has five versions at 0.5 m/s. A pulse has the higher strength above. The motor and pulse can happen separately or together. Both share the same initial state with the untreated walk. Each row below represents 120 five-second trials without added noise. We count a correction only after the motor could affect the readings.

| Events | Falls without action | Falls, immediate | Falls, confirmed | Falls, three readings | Correct motor changes, three readings | Walks passed, three readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neither | 0 | 0 | 0 | 0 | No actions | 120 |
| Push only | 1 | 7 | 1 | 1 | No actions | 117 |
| Motor only | 46 | 0 | 0 | 0 | 120 | 118 |
| Random timing | 59 | 14 | 7 | 3 | 119 | 112 |
| Same instant | 70 | 5 | 8 | 4 | 119 | 111 |

On pushed robots with healthy motors, the three readings gave zero false interventions, versus 62 immediate and 41 confirmed. The 95% Wilson interval for zero in 120 extends to 3.10%. On simultaneous events, the interval for 119 correct changes in 120 is 95.43% to 99.85%. The immediate rule also completed 111 walks in this condition. A diagnosis alone cannot guarantee recovery.

Only six random pulses were active when the sign changed. Two untreated walks ended before the planned pulse and two during it. We kept all starts. The three readings prevented 57 falls and caused one in this group. On seed 1254115 the right hip yaw reversed at 1.38 s, the correct repair took effect at 1.48 s and a push arrived at 2.654 s. The repaired robot fell at 3.68 s. Its untreated twin stayed up and covered 2.088 m.

### When do the extra readings hurt?

Taking a second difference amplifies noise. We added independent Gaussian noise only to the copies of joint speed used for monitoring. Both older detectors see the same center readings. The new detector uses the known standard deviation `σ` to add `6σ²` to each diagonal entry of the covariance. It considers only motor faults. These are comparisons of complete systems. The extra speed readings, accurate timing, narrower fault set and known noise level are all advantages.

| Simultaneous events | Falls, immediate | Falls, confirmed | Falls, three readings | Median delay for correct changes, three readings |
| --- | ---: | ---: | ---: | ---: |
| Clean | 5 | 8 | 4 | 100 ms |
| σ = 0.01 rad/s | 5 | 8 | 7 | 180 ms |
| σ = 0.05 rad/s | 6 | 7 | 20 | 440 ms |

The highest noise level still gave 112 correct changes in 120 starts. The robot often fell despite the right diagnosis. Noise levels are illustrative. A real speed sensor might filter readings, deliver them late or share errors across samples. The controller and inner servo always received accurate measurements in this test.

As a separate check, we replayed the earlier development recordings with 0.05 rad/s noise. Giving the detector the correct noise level yielded 58 correct calls on 60 motor reversals. Reusing its clean calibration without the variance adjustment gave 46 correct calls, three premature or wrong calls and 11 misses. These are repeated recordings. They give no new estimate of falls.

## How far apart should the readings be?

The faster monitor had trouble with noisy measurements. What if we gave the motor more time to move between readings? We kept three readings per joint and compared two schedules. Both measure speed when the command changes. The other two readings bracket it by either 2 or 8 ms. Waiting longer leaves 12 ms to compute a correction before the next command, down from 18 ms. We did not test that deadline on a physical robot.

We fit each schedule on the same 32 healthy walks, with the same level of measurement noise as its test. The detector estimated the variation in healthy responses directly from those readings. It received no noise parameter. In the [timing experiment](../agentmimic_tasks/diagnosis/spacing.py), each of 120 new starts faced the same five conditions as above. These starts differ from the preceding test. The comparisons below are within the new experiment.

| Speed noise | Spacing | Falls with simultaneous push and reversal | Correct actions | Median delay for correct actions | False actions after a push alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 2 ms | 3 | 118 | 100 ms | 0 |
| Clean | 8 ms | 3 | 119 | 160 ms | 0 |
| 0.01 rad/s | 2 ms | 3 | 118 | 180 ms | 0 |
| 0.01 rad/s | 8 ms | 4 | 119 | 180 ms | 1 |
| 0.05 rad/s | 2 ms | 16 | 111 | 480 ms | 0 |
| 0.05 rad/s | 8 ms | 8 | 116 | 290 ms | 0 |

Our main comparison was the last pair. Without intervention, 64 of the 120 robots fell. Widening the spacing spared nine falls and cost one. The fall rate fell by 6.67 percentage points. The paired 95% interval for the reduction was 1.67 to 11.67 points, from 10,000 resamples of whole starts with NumPy seed 0. A two-sided exact test on the ten differing pairs gave p = 0.021484375. The medians refer to different sets of correct interventions. In the 110 starts with two correct interventions, the median within-start reduction in delay was 80 ms.

Two cautions matter. Both 50 Hz rules had only four falls in that noisy comparison. On the same starts with just the push, they made 62 and 44 false corrections respectively. Also, at the middle noise level, the wider spacing caused a fall on healthy start 1377926. The robot would have stayed upright without intervention.

### Which motor benefited?

Seven of the nine rescues in the noisiest comparison involved the right hip roll motor. We spotted that pattern after seeing the results. To test it separately, we used [60 more starting states](../agentmimic_tasks/diagnosis/joint_sweep.py). Each start faced the same reversal time at all 12 motors, one motor at a time. We pushed in both directions at that instant. Speed noise stayed at 0.05 rad/s. Each row below counts falls in 120 cases. The last two columns count disagreements between the two timing schedules.

| Reversed motor | Untreated | Immediate 50 Hz | Confirmed 50 Hz | ±2 ms | ±8 ms | Only ±2 fell | Only ±8 fell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Left hip pitch | 119 | 2 | 8 | 9 | 5 | 5 | 1 |
| Left hip roll | 120 | 0 | 1 | 67 | 37 | 32 | 2 |
| Left hip yaw | 27 | 1 | 1 | 0 | 3 | 0 | 3 |
| Left knee | 68 | 10 | 15 | 12 | 12 | 3 | 3 |
| Left ankle pitch | 79 | 16 | 8 | 25 | 28 | 0 | 3 |
| Left ankle roll | 7 | 6 | 5 | 5 | 6 | 0 | 1 |
| Right hip pitch | 116 | 0 | 3 | 3 | 2 | 2 | 1 |
| Right hip roll | 111 | 1 | 10 | 80 | 22 | 59 | 1 |
| Right hip yaw | 8 | 22 | 15 | 6 | 10 | 1 | 5 |
| Right knee | 26 | 2 | 3 | 4 | 2 | 2 | 0 |
| Right ankle pitch | 109 | 18 | 28 | 23 | 25 | 3 | 5 |
| Right ankle roll | 8 | 2 | 2 | 8 | 8 | 0 | 0 |
| All 1,440 cases | 798 | 80 | 99 | 242 | 160 | 107 | 25 |

The wider spacing helped most at the two motors that tilt the hips sideways. They accounted for 88 fewer falls. The other ten motors together had six more. On right hip roll, the wider detector applied 118 correct interventions, up from 65. Across all motors it prevented 644 falls and caused six relative to leaving the robot alone. The narrower detector prevented 557 and caused one. Both 50 Hz rules had fewer falls here. Every case had a real fault, so the cost of their false alarms on healthy robots is absent from this table.

We specified three comparisons before these 60 starts. Widening the spacing reduced the overall fall rate by 5.69 percentage points (95% interval 4.44 to 6.94). The reduction at right hip roll exceeded the average for the other eleven motors by 46.52 points (37.73 to 55.15). It exceeded the left hip roll reduction by 23.33 points (11.67 to 35.00). Each interval uses the same 10,000 resamples of 60 starts, keeping all 24 conditions at a start together. The intervals apply separately. This experiment cannot explain the left-right difference or show that it holds for a different gait or controller.

## Two repairs in the same walk

A separate experiment takes each saved controller edit from the [walking test](WALKING.md) and adds a motor error, a velocity error or neither. Each triplet has the same starting state. The monitor needs a separate stream of joint measurements and requested physical offsets on the body side of the new interface. Missing and invalid edits always fail. Each system has 540 opportunities. Uncertainty estimates resample all nine trials for each hardware manual together.

Even with the exact algebraic conversion, the monitor made a consequential mistake. It called the left ankle pitch at 0.32 seconds on seed 912013 and acted at 0.34. A right hip yaw error arrived at 1.02. Without intervention the robot stayed upright but covered only 1.198 m. With the premature action it fell at 1.74 seconds. Across all 540 trials with the exact conversion the monitor prevented 65 falls and induced one.

## Rerun

Use the [pinned Unitree scene and simulator versions](DIAGNOSIS.md#reproduce-the-simulation). Set `G1_XML` to the scene and `DATA` to the paired evaluation directory. Each command requires a fresh output directory. Only the last command reads the model scores and arrays.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
task=agentmimic_tasks/diagnosis
out=$(mktemp -d)
python3 "$task/monitor_eval.py" --scene "$G1_XML" --out "$out/direction"
python3 "$task/response_eval.py" --scene "$G1_XML" --out "$out/response"
python3 "$task/endurance.py" --scene "$G1_XML" --out "$out/endurance"
python3 "$task/confirmation.py" --scene "$G1_XML" --out "$out/confirmation"
python3 "$task/disturbance.py" --scene "$G1_XML" --out "$out/disturbance"
python3 "$task/edge_eval.py" --scene "$G1_XML" --out "$out/edge"
python3 "$task/spacing.py" --scene "$G1_XML" --out "$out/spacing"
python3 "$task/joint_sweep.py" --scene "$G1_XML" --out "$out/joints"
python3 "$task/combined.py" --scene "$G1_XML" --trial "$DATA" --out "$out/combined"
echo "$out"
```

The comparison uses the single-fault setting of [EDIT](https://arxiv.org/abs/2612.14417) as motivation. [De Luca and Mattone](https://www.diag.uniroma1.it/~labrob/pub/papers/IROS05_FDI.pdf) describe identifying robot actuator faults from residuals. Our accumulation rule follows the idea of [Page's cumulative sum](https://doi.org/10.1093/biomet/41.1-2.100). This study measures a specific sign correction on one simulated body and one walking controller. It does not demonstrate recovery from mechanical damage or reversed actuator torque on a physical robot.
