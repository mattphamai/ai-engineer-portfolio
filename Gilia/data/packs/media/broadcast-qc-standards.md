# Broadcast Technical QC and Loudness Standards

Master broadcast deliveries must pass automated and manual technical QC prior to network transmission or SVOD ingestion:
- **European / EBU R128 deliveries**: integrated program loudness `-23.0 LUFS` (±0.5 LU tolerance) with a maximum true peak level of `-1.0 dBTP`.
- **North American / ATSC A/85 deliveries**: integrated dialogue-gated loudness `-24.0 LKFS` (±2.0 LU tolerance) with a maximum true peak level of `-2.0 dBTP`.
- **Photosensitive Epilepsy (PSE / Harding test)**: luminance and red-transition flashes may never exceed 3 flashes per second across more than 25% of the active frame. Failing shots must be optical-dimmed and re-verified, never waived by an editor.
- **Closed Captions**: CEA-608 / CEA-708 and WebVTT sidecars must stay synchronized within `±100 ms` of spoken dialogue and include non-speech speaker and sound cues (`[music]`, `[applause]`).
