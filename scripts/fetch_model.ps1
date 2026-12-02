# Download the pinned Nanbeige4.2-3B conversion source closure. This is a
# human-run provisioning helper, never an installer or an inference path.
[CmdletBinding()]
param(
    [string]$Dest,
    [string]$Revision = 'f56ec5a9650268aa098496734743c25ea778bd2d',
    [switch]$AllowUntrustedRevision,
    [string]$Catalog,
    [switch]$CheckOnly,
    [string]$TestBaseUrl
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$DefaultRevision = 'f56ec5a9650268aa098496734743c25ea778bd2d'
$Model = 'Nanbeige4.2-3B'
$DefaultBase = 'https://huggingface.co/Nanbeige/Nanbeige4.2-3B/resolve'
$MarginBytes = [int64]67108864
$script:LockDir = $null
$script:LockOwned = $false
$script:JournalDir = $null
$script:VerifiedNames = @{}
$UserAgent = 'franken_nlp-agent (+https://github.com/Dicklesworthstone/franken_nlp)'

function Write-Log([string]$Message) {
    [Console]::Error.WriteLine("{0} FETCH_MODEL {1}" -f [DateTime]::UtcNow.ToString('o'), $Message)
}

function Write-Usage {
    [Console]::Error.WriteLine('Usage: scripts/fetch_model.ps1 [-Dest DIR] [-CheckOnly]')
    [Console]::Error.WriteLine('       scripts/fetch_model.ps1 -Revision REV -AllowUntrustedRevision -Catalog FILE [-Dest DIR]')
    [Console]::Error.WriteLine('Downloads the pinned source closure for fnlp convert; it is not an end-user installer.')
}

function Write-ResumeGuidance {
    $resumeOptions = ''
    if ($Revision -ne $DefaultRevision) { $resumeOptions += " -Revision '$($Revision.Replace("'", "''"))'" }
    if ($AllowUntrustedRevision) { $resumeOptions += ' -AllowUntrustedRevision' }
    if ($Catalog) { $resumeOptions += " -Catalog '$($Catalog.Replace("'", "''"))'" }
    if ($TestBaseUrl) { $resumeOptions += " -TestBaseUrl '$($TestBaseUrl.Replace("'", "''"))'" }
    [Console]::Error.WriteLine(('RESUME command=pwsh -File scripts/fetch_model.ps1 -Dest "{0}"{2} journal_dir="{1}" note="retry resumes secure journal-bound partials rather than restarting"' -f $Dest, $script:JournalDir, $resumeOptions))
}

function Release-Lock {
    # Failed acquisition must never remove another downloader's directory.
    if ($script:LockOwned -and $null -ne $script:LockDir) {
        try { [IO.Directory]::Delete($script:LockDir, $false); $script:LockOwned = $false }
        catch { Write-Log "LOCK_RELEASE_DEFERRED path=$script:LockDir" }
    }
}

function Exit-Fetch([int]$Code, [string]$Message = '') {
    if ($Message) { Write-Log "ERROR code=$Code detail=$Message" }
    if ($Code -ne 0) { Write-ResumeGuidance }
    # The invocation's finally block owns release, including unexpected errors
    # and pipeline cancellation. Never release while a transfer is unwinding.
    exit $Code
}

function Get-DefaultCatalog {
@'
model-00001-of-00002.safetensors|4973547960|09d265d5ec837bc64462796b7f8c110be9a135a55ed7a6eb5d07e0e90c976a94
model-00002-of-00002.safetensors|3366076760|31019e7870a044f44bc3f7e981f8c5ecd42d341e5ca6cfdbfd07fb95d95be389
model.safetensors.index.json|16519|30d8da0fa8b97abc6d9eddfd017a0cb7a649bcbd58caa57804c56c767db5c0f1
config.json|1019|f6cb15b22847664f3a6049dc4b58fdd10f1650d112ac99a1da3d051f17c2ca19
tokenizer.json|18450979|1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f
tokenizer.model|2782298|fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36
tokenizer_config.json|10990|3edfa64a0826a77e9412b9008f1febf3fe906a68fd616b6de4cd15897a8c8518
added_tokens.json|174|9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf
special_tokens_map.json|623|b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0
generation_config.json|187|68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746
'@ -split "`r?`n" | Where-Object { $_ }
}

function Get-Catalog {
    if ($Catalog) {
        if (-not (Test-Path -LiteralPath $Catalog -PathType Leaf)) { Exit-Fetch 2 "catalog does not exist: $Catalog" }
        $lines = Get-Content -LiteralPath $Catalog
    } else { $lines = Get-DefaultCatalog }
    $seen = @{}
    $total = [int64]0
    $entries = foreach ($line in $lines) {
        if (-not $line.Trim()) { continue }
        $parts = $line -split '\|', 3
        if ($parts.Count -ne 3 -or $parts[0] -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$' -or $parts[0] -match '\.\.' -or $parts[1] -notmatch '^\d+$' -or $parts[2] -notmatch '^[a-f0-9]{64}$' -or $seen.ContainsKey($parts[0])) {
            Exit-Fetch 2 "malformed catalog entry: $line"
        }
        $length = [int64]0
        if ($parts[1] -notmatch '^(0|[1-9][0-9]*)$' -or -not [int64]::TryParse($parts[1], [ref]$length) -or
            $total -gt ([int64]::MaxValue - $MarginBytes - $length)) {
            Exit-Fetch 2 'catalog byte total exceeds supported disk arithmetic'
        }
        $total += $length
        $seen[$parts[0]] = $true
        [PSCustomObject]@{ Name = $parts[0]; Length = $length; Sha256 = $parts[2] }
    }
    if (-not $entries -or @($entries).Count -eq 0) { Exit-Fetch 2 'catalog has no entries' }
    if (-not $Catalog) {
        if (@($entries).Count -ne 10 -or $total -ne 8360887509) { Exit-Fetch 1 'embedded catalog invariant failed' }
    }
    return @($entries)
}

function Test-ReparsePoint([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force
    return (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Test-OwnerControlledWindowsAcl([string]$Path) {
    $acl = Get-Acl -LiteralPath $Path
    $current = [Security.Principal.WindowsIdentity]::GetCurrent()
    $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier])
    if ($null -eq $current.User -or $null -eq $owner -or $owner.Value -ne $current.User.Value) {
        return $false
    }

    # SYSTEM and local Administrators are privileged machine principals; every
    # non-privileged write grant must name the current owner directly. Treat an
    # unresolvable SID as untrusted rather than guessing at its authority.
    $trustedWriterSids = @($current.User.Value, 'S-1-5-18', 'S-1-5-32-544')
    $writeRights =
        [Security.AccessControl.FileSystemRights]::WriteData -bor
        [Security.AccessControl.FileSystemRights]::AppendData -bor
        [Security.AccessControl.FileSystemRights]::WriteExtendedAttributes -bor
        [Security.AccessControl.FileSystemRights]::WriteAttributes -bor
        [Security.AccessControl.FileSystemRights]::Delete -bor
        [Security.AccessControl.FileSystemRights]::DeleteSubdirectoriesAndFiles -bor
        [Security.AccessControl.FileSystemRights]::ChangePermissions -bor
        [Security.AccessControl.FileSystemRights]::TakeOwnership
    foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
        if ($rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow) { continue }
        if (($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
        if (($rule.FileSystemRights -band $writeRights) -eq 0) { continue }
        if ($trustedWriterSids -notcontains $rule.IdentityReference.Value) { return $false }
    }
    return $true
}

function Assert-OwnerControlledDirectory([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force
    if (-not $item.PSIsContainer -or (Test-ReparsePoint $Path)) { Exit-Fetch 4 "destination must be a non-reparse directory: $Path" }
    if ($env:OS -eq 'Windows_NT') {
        if (-not (Test-OwnerControlledWindowsAcl $Path)) { Exit-Fetch 4 "destination ACL grants write authority beyond the owner-controlled root: $Path" }
    }
}

function Test-SecureRegularFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if (Test-ReparsePoint $Path) { return $false }
    if ($env:OS -eq 'Windows_NT') {
        if (-not (Test-OwnerControlledWindowsAcl $Path)) { return $false }
    }
    return $true
}

function Ensure-Destination {
    New-Item -ItemType Directory -Path $Dest -Force | Out-Null
    Assert-OwnerControlledDirectory $Dest
    $script:JournalDir = Join-Path $Dest '.fnlp-fetch-journals'
    New-Item -ItemType Directory -Path $script:JournalDir -Force | Out-Null
    Assert-OwnerControlledDirectory $script:JournalDir
}

function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Get-Length([string]$Path) { [int64](Get-Item -LiteralPath $Path -Force).Length }

function Test-VerifiedFile([string]$Path, [int64]$ExpectedLength, [string]$ExpectedSha256) {
    if (-not (Test-SecureRegularFile $Path)) {
        $kind = if (Test-Path -LiteralPath $Path) { 'reparse-or-owner-refused' } else { 'missing' }
        Write-Log "VERIFY RESULT=FAIL file=$([IO.Path]::GetFileName($Path)) expected_bytes=$ExpectedLength observed_bytes=$kind expected_sha256=$ExpectedSha256 observed_sha256=$kind"
        return $false
    }
    $actualLength = Get-Length $Path
    $actualSha256 = Get-Sha256 $Path
    if ($actualLength -ne $ExpectedLength -or $actualSha256 -ne $ExpectedSha256) {
        Write-Log "VERIFY RESULT=FAIL file=$([IO.Path]::GetFileName($Path)) expected_bytes=$ExpectedLength observed_bytes=$actualLength expected_sha256=$ExpectedSha256 observed_sha256=$actualSha256"
        return $false
    }
    Write-Log "VERIFY RESULT=PASS file=$([IO.Path]::GetFileName($Path)) observed_bytes=$actualLength sha256=$actualSha256"
    return $true
}

function Quarantine([string]$Path, [string]$Reason) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $qdir = Join-Path $Dest 'quarantine'
    New-Item -ItemType Directory -Path $qdir -Force | Out-Null
    Assert-OwnerControlledDirectory $qdir
    $observed = if (Test-SecureRegularFile $Path) { Get-Sha256 $Path } elseif (Test-ReparsePoint $Path) { 'reparse-refused' } else { 'unreadable' }
    $target = Join-Path $qdir (([IO.Path]::GetFileName($Path)) + '.' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '.' + $PID + '.' + $observed)
    Move-Item -LiteralPath $Path -Destination $target -ErrorAction Stop
    Add-Content -LiteralPath (Join-Path $qdir 'quarantine.log') -Value ("{0} QUARANTINE file={1} target={2} observed_sha256={3} reason={4}" -f [DateTime]::UtcNow.ToString('o'), $Path, $target, $observed, $Reason)
    Write-Log "QUARANTINE file=$([IO.Path]::GetFileName($Path)) observed_sha256=$observed reason=$Reason"
}

function Get-JournalText([string]$Url, $Entry) {
    "url=$Url`nrevision=$Revision`nname=$($Entry.Name)`nbytes=$($Entry.Length)`nsha256=$($Entry.Sha256)`n"
}

function Write-NewUtf8File([string]$Path, [string]$Content) {
    $stream = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $writer = [IO.StreamWriter]::new($stream, [Text.UTF8Encoding]::new($false), 4096, $true)
        try { $writer.Write($Content); $writer.Flush() } finally { $writer.Dispose() }
        $stream.Flush($true)
    } finally { $stream.Dispose() }
}

function Test-Journal([string]$Path, [string]$Url, $Entry) {
    if (-not (Test-SecureRegularFile $Path)) { return $false }
    return ((Get-Content -LiteralPath $Path -Raw) -eq (Get-JournalText $Url $Entry))
}

function Ensure-PartialAndJournal([string]$Partial, [string]$Journal, [string]$Url, $Entry) {
    if (Test-Path -LiteralPath $Partial -PathType Leaf) {
        if (Test-ReparsePoint $Partial) { Exit-Fetch 1 "refused reparse-point partial=$Partial" }
        if ((Test-Path -LiteralPath $Journal) -and (Test-ReparsePoint $Journal)) { Exit-Fetch 1 "refused reparse-point journal=$Journal" }
        if (-not (Test-SecureRegularFile $Partial) -or -not (Test-Journal $Journal $Url $Entry)) {
            Quarantine $Partial 'unbound-or-mismatched-partial'
            if (Test-Path -LiteralPath $Journal) { Quarantine $Journal 'mismatched-journal' }
        }
    } elseif (Test-Path -LiteralPath $Journal) { Quarantine $Journal 'orphaned-journal' }
    if (-not (Test-Path -LiteralPath $Partial)) {
        try { [IO.File]::Open($Partial, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None).Dispose() }
        catch { Exit-Fetch 1 "refused to create secure partial=$Partial" }
    }
    if (-not (Test-Path -LiteralPath $Journal)) {
        try { Write-NewUtf8File $Journal (Get-JournalText $Url $Entry) }
        catch { Exit-Fetch 1 "refused to create journal=$Journal" }
    }
    if (-not (Test-SecureRegularFile $Partial) -or -not (Test-Journal $Journal $Url $Entry)) { Exit-Fetch 1 "partial/journal binding rejected name=$($Entry.Name)" }
}

function Initialize-VerifiedFiles($Entries) {
    # Called once under the revision lock. A pathname or matching length alone
    # never earns the cache or disk credit used by this invocation.
    foreach ($entry in $Entries) {
        $path = Join-Path $Dest $entry.Name
        if ((Test-Path -LiteralPath $path) -and (Test-VerifiedFile $path $entry.Length $entry.Sha256)) {
            $script:VerifiedNames[$entry.Name] = $true
        }
    }
}

function Get-RemainingDownloadBytes($Entries) {
    $remaining = [int64]0
    foreach ($entry in $Entries) {
        if ($script:VerifiedNames.ContainsKey($entry.Name)) { continue }
        $partial = Join-Path $Dest ($entry.Name + '.partial')
        $journal = Join-Path $script:JournalDir ($entry.Name + '.journal')
        $url = if ($TestBaseUrl) { $TestBaseUrl.TrimEnd('/') + '/' + $entry.Name } else { "$DefaultBase/$Revision/$($entry.Name)" }
        $retained = [int64]0
        if ((Test-SecureRegularFile $partial) -and (Test-Journal $journal $url $entry)) {
            $retained = Get-Length $partial
            if ($retained -lt 0 -or $retained -gt $entry.Length) { $retained = 0 }
        }
        # A journal-bound prefix earns storage credit only. The whole-file
        # length and SHA-256 checks still decide whether it becomes a final.
        $additional = $entry.Length - $retained
        if ($remaining -gt ([int64]::MaxValue - $MarginBytes - $additional)) {
            Exit-Fetch 4 'remaining source bytes exceed supported disk arithmetic'
        }
        $remaining += $additional
    }
    return $remaining
}

function Get-FreeBytes {
    $free = (Get-Item -LiteralPath $Dest).PSDrive.Free
    if ($null -eq $free -or $free -lt 0 -or $free -gt [int64]::MaxValue) {
        Exit-Fetch 4 "cannot determine free space for $Dest"
    }
    return [int64]$free
}

function Assert-Preflight($Entries) {
    $remaining = Get-RemainingDownloadBytes $Entries
    $free = Get-FreeBytes
    $needed = $remaining + $MarginBytes
    # Same-directory rename adds no second payload. Existing quarantines
    # already reduce the filesystem's reported free bytes.
    if ($free -lt $needed) { Exit-Fetch 4 "insufficient disk available=$free needed=$needed remaining=$remaining additional_staging=0 margin=$MarginBytes" }
    Write-Log "PREFLIGHT RESULT=PASS available=$free needed=$needed remaining=$remaining additional_staging=0 margin=$MarginBytes"
}

function Test-EffectiveHost([Uri]$Uri) {
    if (-not $Uri.IsAbsoluteUri -or $Uri.Scheme -ne 'https' -or $Uri.Port -ne 443 -or $Uri.UserInfo -or $Uri.OriginalString -match '[\s\x00-\x1f\x7f\\]') { return $false }
    # $Host is a read-only PowerShell automatic variable.
    $downloadHost = $Uri.Host.ToLowerInvariant()
    if ($downloadHost -notmatch '^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*$') { return $false }
    return $downloadHost -eq 'huggingface.co' -or $downloadHost -eq 'cdn-lfs.huggingface.co' -or $downloadHost -like '*.xethub.hf.co' -or $downloadHost -like '*.cdn.hf.co'
}

function Wait-FetchTask([Threading.Tasks.Task]$Task, [TimeSpan]$IdleTimeout = [TimeSpan]::FromSeconds(60)) {
    # Blocking GetResult on a silent HTTP body prevents PowerShell from
    # observing Ctrl+C / Stop. Yield at a bounded interval until the owned
    # operation finishes; the transfer's finally cancels and drains on Stop
    # or timeout. HttpClient.Timeout does not cover the response body when
    # ResponseHeadersRead is selected, so every body read needs this bound.
    if ($IdleTimeout -le [TimeSpan]::Zero) { throw [ArgumentOutOfRangeException]::new('IdleTimeout') }
    $idle = [Diagnostics.Stopwatch]::StartNew()
    while (-not $Task.IsCompleted) {
        if ($idle.Elapsed -ge $IdleTimeout) {
            throw [TimeoutException]::new("source transfer made no progress within $($IdleTimeout.TotalSeconds) seconds")
        }
        Start-Sleep -Milliseconds 100
    }
    return $Task.GetAwaiter().GetResult()
}

function Download-Partial([string]$Url, [string]$Partial, [string]$Journal, $Entry,
    [TimeSpan]$IdleTimeout = [TimeSpan]::FromSeconds(60)) {
    # True means transport completed, pending the caller's digest check. False
    # means an HTTP 200 refused a nonempty Range before any body was consumed;
    # the caller may quarantine/re-admit one fresh transfer after cleanup.
    $lastError = $null
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        try {
            # A failed body can leave an authenticated partial behind. Rebind
            # Range on every attempt so retry appends only the bytes still
            # missing, never a duplicate prefix.
            $start = Get-Length $Partial
            if ($start -gt $Entry.Length) {
                throw "partial exceeds expected length expected=$($Entry.Length) observed=$start"
            }
            # A prior body may have completed just before its transport failed.
            # Its bound journal and the caller's SHA-256 verification decide
            # whether it can activate; never issue an un-ranged second GET.
            if ($start -eq $Entry.Length) { return $true }
            $expectedBodyBytes = $Entry.Length - $start
            $requestedUri = [Uri]$Url
            $handler = [Net.Http.HttpClientHandler]::new()
            $handler.AllowAutoRedirect = $false
            $handler.UseCookies = $false
            $client = [Net.Http.HttpClient]::new($handler)
            $request = $null
            $response = $null
            $input = $null
            $output = $null
            $pendingTransfer = $null
            $transferCancellation = [Threading.CancellationTokenSource]::new()
            $cleanupError = $null
            $rangeRefused = $false
            try {
                for ($redirects = 0; ; $redirects++) {
                    if (-not $TestBaseUrl -and -not (Test-EffectiveHost $requestedUri)) {
                        Write-Log "REDIRECT_HOST_REFUSED phase=pre-contact activation=refused effective_url=$requestedUri"
                        throw "redirect host refused effective_url=$requestedUri"
                    }
                    $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Get, $requestedUri)
                    $request.Headers.UserAgent.ParseAdd($UserAgent)
                    if ($start -gt 0) { $request.Headers.Range = [Net.Http.Headers.RangeHeaderValue]::Parse("bytes=$start-") }
                    $pendingTransfer = $client.SendAsync($request, [Net.Http.HttpCompletionOption]::ResponseHeadersRead, $transferCancellation.Token)
                    $response = Wait-FetchTask $pendingTransfer $IdleTimeout
                    $pendingTransfer = $null
                    if ([int]$response.StatusCode -notin @(301, 302, 303, 307, 308)) { break }
                    if ($redirects -ge 8) { throw 'redirect limit exceeded maximum=8' }
                    $location = $response.Headers.Location
                    if ($null -eq $location) { throw 'redirect response has no Location' }
                    $requestedUri = [Uri]::new($requestedUri, $location)
                    # Never consume a redirect body or forward request headers
                    # through an automatic redirect. Validate the resolved URI
                    # before the next request, including relative Location.
                    $response.Dispose(); $response = $null
                    $request.Dispose(); $request = $null
                }
                if (-not $response.IsSuccessStatusCode) { throw "HTTP status $([int]$response.StatusCode)" }
                if ($start -gt 0 -and $response.StatusCode -eq [Net.HttpStatusCode]::OK) {
                    $rangeRefused = $true
                } elseif ($start -gt 0) {
                    if ($response.StatusCode -ne [Net.HttpStatusCode]::PartialContent) { throw 'server refused secure Range resume' }
                    $contentRange = $response.Content.Headers.ContentRange
                    $expectedEnd = $Entry.Length - 1
                    if ($null -eq $contentRange -or $contentRange.From -ne $start -or $contentRange.To -ne $expectedEnd -or $contentRange.Length -ne $Entry.Length) {
                        throw "server returned mismatched Content-Range expected=bytes $start-$expectedEnd/$($Entry.Length) actual=$contentRange"
                    }
                }
                if (-not $rangeRefused) {
                    $contentLength = $response.Content.Headers.ContentLength
                    if ($null -ne $contentLength -and $contentLength -ne $expectedBodyBytes) {
                        throw "server returned mismatched Content-Length expected=$expectedBodyBytes actual=$contentLength"
                    }
                    $pendingTransfer = $response.Content.ReadAsStreamAsync()
                    $input = Wait-FetchTask $pendingTransfer $IdleTimeout
                    $pendingTransfer = $null
                    $output = [IO.File]::Open($Partial, [IO.FileMode]::Append, [IO.FileAccess]::Write, [IO.FileShare]::None)
                    $buffer = New-Object byte[] 1048576
                    $nextLog = [DateTime]::UtcNow
                    $receivedBytes = [int64]0
                    while ($true) {
                        $pendingTransfer = $input.ReadAsync($buffer, 0, $buffer.Length, $transferCancellation.Token)
                        $read = Wait-FetchTask $pendingTransfer $IdleTimeout
                        $pendingTransfer = $null
                        if ($read -eq 0) { break }
                        if ([int64]$read -gt ($expectedBodyBytes - $receivedBytes)) {
                            throw "response body exceeds expected length expected=$expectedBodyBytes observed_at_least=$($receivedBytes + $read)"
                        }
                        $output.Write($buffer, 0, $read)
                        $receivedBytes += $read
                        if ([DateTime]::UtcNow -ge $nextLog) { Write-Log "PROGRESS file=$($Entry.Name) bytes=$($output.Length) expected_bytes=$($Entry.Length)"; $nextLog = [DateTime]::UtcNow.AddSeconds(5) }
                    }
                    if ($receivedBytes -ne $expectedBodyBytes) {
                        throw "response body length mismatch expected=$expectedBodyBytes actual=$receivedBytes"
                    }
                    $output.Flush($true)
                }
            } finally {
                # Only this pipeline writes the partial, synchronously. Stop
                # network work, close every owned handle, then observe the
                # actual outstanding task before releasing the revision lock.
                # A failing disposer must not skip the remaining cleanup.
                try { $transferCancellation.Cancel() } catch { $cleanupError = $_ }
                foreach ($owned in @($output, $input, $response, $request, $client, $handler)) {
                    if ($null -ne $owned) {
                        try { $owned.Dispose() }
                        catch { if ($null -eq $cleanupError) { $cleanupError = $_ } }
                    }
                }
                if ($null -ne $pendingTransfer) {
                    try {
                        $unclaimedResult = $pendingTransfer.GetAwaiter().GetResult()
                        # Stop may arrive after headers/stream acquisition
                        # completed but before its result was assigned above.
                        if ($unclaimedResult -is [IDisposable]) { $unclaimedResult.Dispose() }
                    } catch {
                        # A cancelled or faulted task is terminal and drained.
                        # Preserve the original transfer error / pipeline Stop.
                    }
                }
                $transferCancellation.Dispose()
            }
            if ($null -ne $cleanupError) { throw $cleanupError }
            return (-not $rangeRefused)
        } catch [Management.Automation.PipelineStoppedException] {
            # Cancellation is never converted into another mirror/retry.
            throw
        } catch {
            $lastError = $_.Exception.Message
            if ($attempt -lt 4) { Start-Sleep -Seconds $attempt }
        }
    }
    Exit-Fetch 3 "network failure url=$Url attempts=4 detail=$lastError journal=$Journal"
}

function Download-One($Entry, $Entries) {
    $url = if ($TestBaseUrl) { $TestBaseUrl.TrimEnd('/') + '/' + $Entry.Name } else { "$DefaultBase/$Revision/$($Entry.Name)" }
    $final = Join-Path $Dest $Entry.Name
    $partial = "$final.partial"
    $journal = Join-Path $script:JournalDir ($Entry.Name + '.journal')
    Write-Log "START file=$($Entry.Name) expected_bytes=$($Entry.Length) url=$url"
    if ($script:VerifiedNames.ContainsKey($Entry.Name)) { Write-Log "DECISION=HIT file=$($Entry.Name)"; return }
    if (Test-Path -LiteralPath $final) {
        if (Test-VerifiedFile $final $Entry.Length $Entry.Sha256) {
            $script:VerifiedNames[$Entry.Name] = $true
            Write-Log "DECISION=HIT file=$($Entry.Name)"; return
        }
        Quarantine $final 'existing-file-verification-failed'
    }
    Ensure-PartialAndJournal $partial $journal $url $Entry
    $start = Get-Length $partial
    $partialVerified = $false
    if ($start -gt $Entry.Length) {
        Quarantine $partial 'partial-longer-than-expected'
        Quarantine $journal 'partial-longer-than-expected'
        Ensure-PartialAndJournal $partial $journal $url $Entry
        $start = 0
    } elseif ($start -eq $Entry.Length) {
        # A transport may have finished immediately before interruption. Only
        # the exact length AND digest authorize its no-transfer publication.
        if (Test-VerifiedFile $partial $Entry.Length $Entry.Sha256) {
            $partialVerified = $true
            Write-Log "DECISION=RESUME_VERIFIED file=$($Entry.Name) existing_bytes=$start"
        } else {
            Write-Log "DECISION=RESTART file=$($Entry.Name) reason=completed-partial-verification-failed"
            Quarantine $partial 'completed-partial-verification-failed'
            Quarantine $journal 'completed-partial-verification-failed'
            Ensure-PartialAndJournal $partial $journal $url $Entry
            $start = 0
        }
    }
    if (-not $partialVerified) {
        # Quarantine retains the rejected bytes. Remove their storage credit
        # before deciding whether a new download fits on this filesystem.
        Assert-Preflight $Entries
        Write-Log ("DECISION={0} file={1} existing_bytes={2} expected_bytes={3}" -f $(if ($start -gt 0) {'RESUME'} else {'MISS'}), $Entry.Name, $start, $Entry.Length)
        if (-not (Download-Partial $url $partial $journal $Entry)) {
            # No response bytes were appended. Keep the rejected prefix and
            # its exact authority; a fresh download needs its full disk cost
            # in addition to the quarantine that remains on this filesystem.
            Write-Log "DECISION=RESTART file=$($Entry.Name) reason=server-refused-range-resume"
            Quarantine $partial 'server-refused-range-resume'
            Quarantine $journal 'server-refused-range-resume'
            Ensure-PartialAndJournal $partial $journal $url $Entry
            Assert-Preflight $Entries
            if (-not (Download-Partial $url $partial $journal $Entry)) {
                Exit-Fetch 3 "server refused Range after the single fresh restart file=$($Entry.Name); retaining partial and journal"
            }
        }
        if (-not (Test-VerifiedFile $partial $Entry.Length $Entry.Sha256)) {
            # Do not trap every future invocation behind a full-length bad
            # prefix. Preserve its bytes and binding; the next attempt must
            # acquire and verify a separately admitted fresh copy.
            Quarantine $partial 'completed-download-verification-failed'
            Quarantine $journal 'completed-download-verification-failed'
            Exit-Fetch 1 "digest/length verification failure file=$($Entry.Name) expected_bytes=$($Entry.Length) expected_sha256=$($Entry.Sha256) rejected_bytes=quarantined"
        }
    }
    # A verified retained partial needs no new payload space or network call.
    # Flush before the same-directory, no-replace move, as on a fresh transfer.
    $completed = [IO.File]::Open($partial, [IO.FileMode]::Open, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $completed.Flush($true) } finally { $completed.Dispose() }
    [IO.File]::Move($partial, $final)
    $script:VerifiedNames[$Entry.Name] = $true
    Write-Log "COMPLETE file=$($Entry.Name) observed_bytes=$($Entry.Length) sha256=$($Entry.Sha256)"
}

if ($Revision -notmatch '^[a-f0-9]+$') { Write-Usage; exit 2 }
if (-not $Dest) {
    if ($env:LOCALAPPDATA) {
        $Dest = Join-Path $env:LOCALAPPDATA ("franken_nlp\source\$Model\$Revision")
    } elseif ($env:USERPROFILE) {
        $Dest = Join-Path $env:USERPROFILE (".cache\franken_nlp\source\$Model\$Revision")
    } else {
        Exit-Fetch 2 'cannot choose a default destination: LOCALAPPDATA and USERPROFILE are both unset'
    }
}
if ($Revision -ne $DefaultRevision) {
    if (-not $AllowUntrustedRevision -or -not $Catalog) { Write-Log "UNTRUSTED_REVISION_REFUSED revision=$Revision requires -AllowUntrustedRevision and -Catalog"; exit 2 }
    Write-Log "UNTRUSTED_REVISION revision=$Revision catalog=$Catalog; this download is not the default recipe/catalog identity"
} elseif ($Catalog) {
    if (-not $AllowUntrustedRevision) { Write-Log "UNTRUSTED_CATALOG_REFUSED revision=$Revision requires -AllowUntrustedRevision with -Catalog"; exit 2 }
    Write-Log "UNTRUSTED_CATALOG revision=$Revision catalog=$Catalog; this download is not the default recipe/catalog identity"
}
if ($TestBaseUrl -and $env:FNLP_FETCH_ALLOW_TEST_BASE_URL -ne '1') { Exit-Fetch 2 '-TestBaseUrl requires FNLP_FETCH_ALLOW_TEST_BASE_URL=1' }

try {
    Ensure-Destination
    $entries = Get-Catalog
    $script:LockDir = Join-Path $Dest ('.fnlp-fetch-lock-' + $Revision)
    try { New-Item -ItemType Directory -Path $script:LockDir -ErrorAction Stop | Out-Null }
    catch { Exit-Fetch 4 "revision lock busy or stale path=$script:LockDir; do not bypass concurrent access" }
    $script:LockOwned = $true
    Write-Log "LOCK RESULT=PASS path=$script:LockDir"
    if (-not $CheckOnly) { Initialize-VerifiedFiles $entries }

    $failed = $false
    foreach ($entry in $entries) {
        if ($CheckOnly) {
            Write-Log "CHECK_ONLY file=$($entry.Name) expected_bytes=$($entry.Length)"
            $checkPath = Join-Path $Dest $entry.Name
            if (-not (Test-VerifiedFile $checkPath $entry.Length $entry.Sha256)) { $failed = $true }
        } else { Download-One $entry $entries }
    }
    if ($failed) {
        Write-Log "CHECK_ONLY RESULT=FAIL files=$($entries.Count)/$($entries.Count)"; Exit-Fetch 1
    }
    if ($CheckOnly) { Write-Log "CHECK_ONLY RESULT=PASS files=$($entries.Count)/$($entries.Count)" }
    else { Write-Log "FETCH_MODEL RESULT=PASS files=$($entries.Count)/$($entries.Count) bytes=$(($entries | Measure-Object -Property Length -Sum).Sum)" }
    [Console]::Error.WriteLine(('NEXT source="{0}" command="fnlp convert --source {0} --source-manifest docs/truth-pack/nanbeige4.2-3b.source.json --recipe nanbeige42-int8-v1 --arch generic -o nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq"' -f $Dest))
    Exit-Fetch 0
} catch [Management.Automation.PipelineStoppedException] {
    # Ctrl+C / an owning PowerShell host's Stop is terminal, never a retry.
    # Transfer cleanup runs first; the invocation finally releases its lock.
    [Console]::Error.WriteLine('FETCH_MODEL INTERRUPTED retained_partials=journal-bound')
    throw
} catch {
    Exit-Fetch 1 "source acquisition failed detail=$($_.Exception.Message)"
} finally {
    Release-Lock
}
