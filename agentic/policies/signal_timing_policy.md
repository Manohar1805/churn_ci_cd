# Signal timing policy (synthetic city policy used by the agent)

## Change limits
A single timing change adjusts the green phase of one camera's approach:
- Arterial roads: at most 10 seconds per change.
- Collector and local roads: at most 15 seconds per change.
The absolute maximum for any change is 15 seconds. The resulting green time must stay between 10 and 60 seconds.
A change must never be applied without human approval.

## When a change is justified
Extend green only when the current congestion index is at least 0.33 AND the forecast for the next cycle is
medium or high (index 0.33 or more). Shorten green only when the current congestion index is 0.15 or lower and the
forecast stays low. Otherwise take no action. Prefer the smaller change when in doubt.

## Forecast reliability
Every forecast comes with a reliability rating. Base decisions mainly on the congestion index forecast. Delay and
queue forecasts rated low reliability are context only and must not justify a change on their own.

## Change cooldown
A camera whose timing was changed in the last 30 minutes must not be changed again. Wait for the cooldown to end
or escalate to a human operator.

## Reason requirements
The reason is written to the operator log. It must be factual, specific and at most 40 words. State the change in
seconds and the readings it is based on. Any number of seconds in the reason must equal the change exactly.
Do not use alarmist language and do not claim certainty about the future.
