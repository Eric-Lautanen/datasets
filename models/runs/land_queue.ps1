# Single consolidated lander (replaces land_all/land2..land16).
# Drains models/runs/land_queue.txt in order: one "category|file" per
# line. New batches append a line; the lander picks them up. On a
# successful append the staged file is deleted and the queue line is
# removed. On a validation failure the line is removed too (the
# staged file stays on disk for a manual fix + requeue). While the
# corpus lock is busy it retries the same batch - appends are
# serialized by the lock anyway, so one lander loses nothing.
$queue = "models/runs/land_queue.txt"
$idle = 0
while (Test-Path $queue) {
    $lines = @(Get-Content $queue | Where-Object { $_.Trim() -ne "" })
    if ($lines.Count -eq 0) {
        # Linger-poll: deliveries append lines while we run, so only
        # exit after ~10 minutes with an empty queue.
        $idle++
        if ($idle -ge 30) { break }
        Start-Sleep -Seconds 20
        continue
    }
    $idle = 0
    $first = $lines[0]
    $parts = $first.Split("|")
    if ($parts.Count -ne 2) {
        Write-Output "BADLINE $first"
        $lines = $lines[1..($lines.Count - 1)]
        $lines | Set-Content $queue
        continue
    }
    $cat = $parts[0].Trim()
    $file = $parts[1].Trim()
    $outcome = "EXHAUSTED"
    if (Test-Path $file) {
        for ($try = 1; $try -le 200; $try++) {
            $out = cargo run --quiet --manifest-path pipeline/Cargo.toml -- add --category $cat --rows $file --by ember-4821 2>&1 | Out-String
            if ($out -match "appended [1-9]") {
                Write-Output "LANDED $cat : $($out.Trim())"
                Remove-Item $file -ErrorAction SilentlyContinue
                $outcome = "LANDED"
                break
            }
            if ($out -match "locked|failed to remove|Access is denied|Blocking waiting for file lock") { Start-Sleep -Seconds 15; continue }
            if ($out -match "is at target|target_reached") {
                # The door now refuses a full category; drop the staged
                # batch instead of retrying it forever.
                Write-Output "FULL $cat : $($out.Trim())"
                Remove-Item $file -ErrorAction SilentlyContinue
                $outcome = "FULL"
                break
            }
            if ($out -match "appended 0 row\(s\)") {
                # Every row was skipped by a gate (template skeleton, quota,
                # duplicate). Retrying the same file changes nothing.
                Write-Output "REJECTED $cat : $($out.Trim())"
                Remove-Item $file -ErrorAction SilentlyContinue
                $outcome = "REJECTED"
                break
            }
            Write-Output "FAILED $cat : $($out.Trim())"
            $outcome = "FAILED"
            break
        }
    } else {
        Write-Output "MISSING $cat $file"
        $outcome = "MISSING"
    }
    if ($outcome -eq "EXHAUSTED") {
        Write-Output "EXHAUSTED-RETRIES $cat $file (stays at queue head)"
        Start-Sleep -Seconds 60
        continue
    }
    # Remove the head line (only if the head is still this batch).
    $cur = @(Get-Content $queue | Where-Object { $_.Trim() -ne "" })
    if ($cur.Count -gt 0 -and $cur[0] -eq $first) {
        if ($cur.Count -eq 1) {
            Clear-Content $queue
        } else {
            $cur[1..($cur.Count - 1)] | Set-Content $queue
        }
    }
}
Write-Output "land_queue drained; lander exiting"
