# Amendment to the second registration · 22 December 2026

**Deviation after 47 fresh scores were seen.** The 48th fit, new-0846B-4-bend, finished. The original scorer sampled diagnostic features before computing the metrics. Closing the CT reader raised its all-fill exception. The public CT mask removes this region, although m7 contains predictions. The protocol requires resolution of the error and inclusion of the site. No imputed score or new fit is allowed.

Only the diagnostic wrapper changes. On that exact site, after successful sampling, if the CT reader reports all requested bricks as fill and raises its exact empty-volume exception on close, the two CT-derived flags become unknown. Their arrays contain NaN, their event flags are explicitly unknown, and neither its losses nor its opportunities enter either side of either CT comparison. Other failures, including absent m7, still propagate. All masks, the fit, metric, sensitivity tests, threshold sweep, geometry, m7 and error accounting stay unchanged. No case is reselected.

The fix is additive so a running development replay can finish with the original code. The original protocol and registration stay byte-identical in the parent directory. This file is the amendment. The SHA-256 digests are

| File | Original | Amendment |
|---|---|---|
| score_case.py | `dbf761a69e1c19f1d1891b859d2b33bb033367f19931af61683b8f5a7795368d` | `e8885d4d7847a013c9615a01eb7ed6544bc8dd19f68d1eedd9809c610bd3092a` |
| FROZEN.sha256 | `88e33fd08663991a551353fb426722095f2753c883e7d010f1f9cd742d7af903` | unchanged |
| metrics.py | `acd78c149665658ed95f7187f27d7a8868c919de359c78ac7a4d5aee311a23d0` | unchanged |
| diagnostics.py | `d7dc475c95427bd2ef786af50576a1b9b4c254554b5694542b626ae1ea7a7e4e` | unchanged |
| fit_case.py | `ce4a8bfff03eacc5a0734d35d24962e3b19da54bf353c290a287575e2b6a9b94` | unchanged |
| PROTOCOL.md | `33788c65bd7c607782485ea4e3d26daf8cb50386bdd9025e0001fe8887bdce9a` | see fix/PATCH.sha256 for this separate amendment |
| resume.py | absent | `fa9eba20111a99f9dca451edd3ae38c85722203ba66f64ffdadaae53dbedc8be` |
| resume.sh | absent | `3a72f5b6463ac1d645f9d0afe8cde527c771af03c96ff321d7f62341eb85e431` |
| check_copy.py | absent | `a43390dde7c6500da9e267eb7c7e24fed343960f11e3c82011530d9456fd389e` |

From the project root, with the patch archive in the study directory, use

```sh
(tar -xzf next-fix.tar.gz && bash next/fix/resume.sh proof2)
```

The runner validates the base manifest, patch manifest, registration, order and all 47 successful JSON lines. It only opens the existing 48th fit and records its SHA-256 before and after the call. The original 47 complete lines including line endings have concatenated SHA-256 `f4336d1dcd3ca3526251df267b18df4ce36d0830df034ec57673c1348072966b`. The repaired output must retain those exact bytes. Both the original protocol.json and all 47 per-site files remain untouched. Repeating the command reuses the saved result. No development run or rendering is launched.

Return proof2/resume48.tar.gz separately from any replay or figures. It includes the primary 48-site results, sensitivity without the site, comparison.md, amendment.json and both protocols. For an offline copy test only, run `python3 next/fix/check_copy.py proof2-partial` from the study directory. It substitutes a marker for the missing result in a temporary directory, tests restart and tamper rejection, and exercises synthetic fill handling. It never scores a site.
