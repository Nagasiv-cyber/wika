<?php
/**
 * XAMPP MySQL / MariaDB Auto-Setup Connection (db_config.php) — v7 QC Set-Approval Edition
 * Creates `detection_logs` AND `approved_sets` tables automatically in `wika_ml_db`.
 */
$DB_HOST = "127.0.0.1";
$DB_PORT = 3306;
$DB_USER = "root";
$DB_PASS = "";
$DB_NAME = "wika_ml_db";

function get_db_connection() {
    global $DB_HOST, $DB_PORT, $DB_USER, $DB_PASS, $DB_NAME;
    $mysqli = @new mysqli($DB_HOST, $DB_USER, $DB_PASS, "", $DB_PORT);
    if ($mysqli->connect_errno) {
        return [null, "MySQL connection failed: " . $mysqli->connect_error . " (Start MySQL in XAMPP Control Panel)"];
    }
    $mysqli->query("CREATE DATABASE IF NOT EXISTS `$DB_NAME` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci");
    $mysqli->select_db($DB_NAME);
    $mysqli->query("
        CREATE TABLE IF NOT EXISTS `detection_logs` (
            `id` INT AUTO_INCREMENT PRIMARY KEY,
            `detected_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            `source_mode` VARCHAR(64) NOT NULL,
            `object_name` VARCHAR(80) NOT NULL,
            `class_id` TINYINT NOT NULL,
            `confidence` DECIMAL(6,4) NOT NULL,
            `bbox_xyxy` VARCHAR(64) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    ");
    $mysqli->query("
        CREATE TABLE IF NOT EXISTS `approved_sets` (
            `id` INT AUTO_INCREMENT PRIMARY KEY,
            `set_code` VARCHAR(32) NOT NULL,
            `approved_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            `source_mode` VARCHAR(64) NOT NULL,
            `screenshot_file` VARCHAR(160) NOT NULL,
            `items_verified` VARCHAR(255) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    ");
    return [$mysqli, null];
}
?>
