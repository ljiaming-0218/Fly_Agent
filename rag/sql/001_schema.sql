CREATE TABLE IF NOT EXISTS maintenance_sources (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    source_file VARCHAR(255) NOT NULL,
    source_sheet VARCHAR(128) NOT NULL,
    category VARCHAR(32) NOT NULL,
    content_sha256 CHAR(64) NOT NULL,
    imported_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_manual_source (source_file, source_sheet)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS maintenance_records (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    source_id BIGINT UNSIGNED NOT NULL,
    error_code VARCHAR(64) NOT NULL,
    fields_json JSON NOT NULL,
    row_start INT UNSIGNED NOT NULL,
    row_end INT UNSIGNED NOT NULL,
    UNIQUE KEY uq_manual_row (source_id, row_start),
    KEY idx_manual_error_code (error_code),
    CONSTRAINT fk_manual_source FOREIGN KEY (source_id) REFERENCES maintenance_sources(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
