ALTER TABLE beat_analyses
    ALTER COLUMN engine SET DEFAULT 'madmom-infer',
    ALTER COLUMN engine_version SET DEFAULT '0.2.0';
