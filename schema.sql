-- ============================================================
-- Multimodal Genomic-Clinical AI — PostgreSQL Schema
-- ============================================================

-- Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ────────────────────────────────────────────────────────────
-- Patients
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS patients (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      VARCHAR(64) UNIQUE NOT NULL,
    age             INTEGER CHECK (age BETWEEN 0 AND 130),
    sex             SMALLINT CHECK (sex IN (0, 1)),   -- 0=male, 1=female
    bmi             NUMERIC(5,2),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_patients_patient_id ON patients(patient_id);

-- ────────────────────────────────────────────────────────────
-- Genomic Data
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS genomic_data (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    snp_count       INTEGER,
    maf_threshold   NUMERIC(5,4) DEFAULT 0.01,
    pca_components  INTEGER DEFAULT 50,
    vae_latent_dim  INTEGER DEFAULT 16,
    embedding       JSONB,          -- float array stored as JSON
    vcf_file_path   TEXT,
    processed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_genomic_patient ON genomic_data(patient_id);

-- ────────────────────────────────────────────────────────────
-- Clinical Notes
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS clinical_notes (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    note_text       TEXT,
    note_type       VARCHAR(64),    -- admission, discharge, progress, radiology
    text_embedding  JSONB,          -- 256-dim float array
    ner_entities    JSONB,          -- extracted entities
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_notes_patient ON clinical_notes(patient_id);
CREATE INDEX idx_notes_type ON clinical_notes(note_type);

-- ────────────────────────────────────────────────────────────
-- Structured Clinical Data
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS clinical_structured (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id              UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    recorded_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Vitals
    heart_rate              NUMERIC(6,2),
    systolic_bp             NUMERIC(6,2),
    diastolic_bp            NUMERIC(6,2),
    respiratory_rate        NUMERIC(6,2),
    temperature             NUMERIC(5,2),
    oxygen_saturation       NUMERIC(5,2),
    -- Labs
    glucose                 NUMERIC(8,2),
    hemoglobin              NUMERIC(6,2),
    white_blood_cell_count  NUMERIC(8,3),
    platelet_count          NUMERIC(8,2),
    sodium                  NUMERIC(6,2),
    potassium               NUMERIC(5,2),
    creatinine              NUMERIC(6,3),
    bun                     NUMERIC(6,2),
    alt                     NUMERIC(8,2),
    ast                     NUMERIC(8,2),
    bilirubin               NUMERIC(6,3),
    albumin                 NUMERIC(5,2),
    lactate                 NUMERIC(6,3),
    troponin                NUMERIC(8,4),
    bnp                     NUMERIC(10,2),
    procalcitonin           NUMERIC(8,4),
    -- Engineered features (cached)
    shock_index             NUMERIC(6,3),
    mean_arterial_pressure  NUMERIC(6,2),
    sirs_score              SMALLINT,
    feature_vector          JSONB          -- 32-dim normalised vector
);

CREATE INDEX idx_structured_patient ON clinical_structured(patient_id);
CREATE INDEX idx_structured_time ON clinical_structured(recorded_at);

-- ────────────────────────────────────────────────────────────
-- Medical Images
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS medical_images (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    image_type      VARCHAR(32),    -- xray, mri, ct, mammography
    modality        VARCHAR(32),    -- chest, brain, breast
    file_path       TEXT,
    image_hash      VARCHAR(64),    -- SHA-256 for deduplication
    cnn_embedding   JSONB,          -- 512-dim float array
    gradcam_path    TEXT,           -- path to saved Grad-CAM heatmap
    acquired_at     TIMESTAMPTZ,
    processed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_images_patient ON medical_images(patient_id);
CREATE INDEX idx_images_type ON medical_images(image_type);

-- ────────────────────────────────────────────────────────────
-- Predictions
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id          UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    prediction_run_id   UUID NOT NULL DEFAULT uuid_generate_v4(),  -- groups diseases in same call
    disease             VARCHAR(64) NOT NULL,   -- breast_cancer, parkinsons, sepsis, cardiovascular
    probability         NUMERIC(7,6) CHECK (probability BETWEEN 0 AND 1),
    risk_level          VARCHAR(16) CHECK (risk_level IN ('low','moderate','high','critical')),
    model_version       VARCHAR(32),
    modalities_used     TEXT[],
    shap_values         JSONB,          -- feature → shap_value map
    predicted_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- optional foreign keys to inputs used
    genomic_data_id     UUID REFERENCES genomic_data(id),
    note_id             UUID REFERENCES clinical_notes(id),
    image_id            UUID REFERENCES medical_images(id),
    structured_id       UUID REFERENCES clinical_structured(id)
);

CREATE INDEX idx_predictions_patient ON predictions(patient_id);
CREATE INDEX idx_predictions_disease ON predictions(disease);
CREATE INDEX idx_predictions_run ON predictions(prediction_run_id);
CREATE INDEX idx_predictions_time ON predictions(predicted_at DESC);

-- ────────────────────────────────────────────────────────────
-- Audit Log
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_log (
    id              BIGSERIAL PRIMARY KEY,
    event_time      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    event_type      VARCHAR(64) NOT NULL,   -- PREDICT, DATA_INGEST, MODEL_LOAD, ERROR
    patient_id      UUID,
    user_id         VARCHAR(128),           -- API user / service account
    request_id      UUID,
    endpoint        VARCHAR(256),
    http_status     SMALLINT,
    duration_ms     INTEGER,
    payload_hash    VARCHAR(64),            -- SHA-256 of request payload
    error_message   TEXT,
    metadata        JSONB
);

CREATE INDEX idx_audit_time ON audit_log(event_time DESC);
CREATE INDEX idx_audit_event ON audit_log(event_type);
CREATE INDEX idx_audit_patient ON audit_log(patient_id);

-- ────────────────────────────────────────────────────────────
-- Model Registry
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_registry (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name      VARCHAR(128) NOT NULL,
    model_version   VARCHAR(32) NOT NULL,
    fusion_type     VARCHAR(32),           -- transformer, attention, concat
    checkpoint_path TEXT,
    mlflow_run_id   VARCHAR(64),
    val_auc_macro   NUMERIC(6,4),
    val_f1_macro    NUMERIC(6,4),
    disease_metrics JSONB,                  -- per-disease metrics JSON
    is_active       BOOLEAN NOT NULL DEFAULT FALSE,
    registered_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_name, model_version)
);

CREATE INDEX idx_model_active ON model_registry(is_active) WHERE is_active = TRUE;

-- ────────────────────────────────────────────────────────────
-- Triggers — updated_at auto-update
-- ────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_patients_updated_at
    BEFORE UPDATE ON patients
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- ────────────────────────────────────────────────────────────
-- Views
-- ────────────────────────────────────────────────────────────

-- Latest prediction per patient per disease
CREATE OR REPLACE VIEW v_latest_predictions AS
SELECT DISTINCT ON (patient_id, disease)
    p.id AS prediction_id,
    pat.patient_id AS patient_external_id,
    p.disease,
    p.probability,
    p.risk_level,
    p.model_version,
    p.predicted_at
FROM predictions p
JOIN patients pat ON p.patient_id = pat.id
ORDER BY patient_id, disease, predicted_at DESC;

-- High-risk patient summary
CREATE OR REPLACE VIEW v_high_risk_patients AS
SELECT
    pat.patient_id,
    pat.age,
    pat.sex,
    COUNT(*) FILTER (WHERE pr.risk_level IN ('high','critical')) AS high_risk_disease_count,
    ARRAY_AGG(pr.disease ORDER BY pr.probability DESC)
        FILTER (WHERE pr.risk_level IN ('high','critical')) AS high_risk_diseases,
    MAX(pr.predicted_at) AS last_assessed
FROM patients pat
JOIN v_latest_predictions pr ON pr.patient_external_id = pat.patient_id
GROUP BY pat.patient_id, pat.age, pat.sex
HAVING COUNT(*) FILTER (WHERE pr.risk_level IN ('high','critical')) > 0
ORDER BY high_risk_disease_count DESC;

-- ────────────────────────────────────────────────────────────
-- Seed — initial active model placeholder
-- ────────────────────────────────────────────────────────────
INSERT INTO model_registry (model_name, model_version, fusion_type, is_active, val_auc_macro)
VALUES ('MultimodalTransformer', 'v1.0.0', 'transformer', TRUE, 0.905)
ON CONFLICT (model_name, model_version) DO NOTHING;
