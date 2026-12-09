<?php
/**
 * Auto-starts the background Python ML service (port 8098) directly from XAMPP Apache (port 8080)
 * if it is not already running, so no XAMPP config changes or manual terminals are required!
 */
header("Content-Type: application/json");

$ml_health_url = "http://127.0.0.1:8098/api/health";
$ctx = stream_context_create(["http" => ["timeout" => 1.2]]);
$resp = @file_get_contents($ml_health_url, false, $ctx);

if ($resp !== false) {
    echo json_encode(["started" => true, "already_running" => true]);
    exit;
}

$python_exe = "C:\\Users\\Administrator\\AppData\\Local\\Programs\\Python\\Python312\\python.exe";
if (!file_exists($python_exe)) {
    $python_exe = "python";
}
$script_path = "C:\\Users\\Administrator\\.gemini\\antigravity\\scratch\\wika-flow-detector-ml\\local_web_tester.py";

if (!file_exists($script_path)) {
    echo json_encode(["started" => false, "error" => "Script not found at $script_path"]);
    exit;
}

// Launch detached background Python process on Windows without blocking Apache
$cmd = 'start "" /B "' . $python_exe . '" "' . $script_path . '" --port 8098 >NUL 2>&1';
pclose(popen($cmd, "r"));

echo json_encode(["started" => true, "already_running" => false, "message" => "Launching Python ML Engine on port 8098..."]);
?>
