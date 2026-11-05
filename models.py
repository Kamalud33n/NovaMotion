import uuid
import datetime

from sqlalchemy import (
    Column, String, Integer, Float,
    DateTime, Text, Boolean, ForeignKey, JSON, LargeBinary, Index
)
from sqlalchemy.dialects.mysql import LONGBLOB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database import Base


# Naive-UTC 'now' — session / report timestamps are stored in UTC and converted
# to the viewer's timezone only when displayed (see services/report_builder.py).
def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


# ID generators 
def new_patient_id() -> str:
    return f"PAT-{uuid.uuid4().hex[:8].upper()}"


def new_session_id() -> str:
    return f"SES-{uuid.uuid4().hex[:8].upper()}"


def new_user_id() -> str:
    return f"USR-{uuid.uuid4().hex[:8].upper()}"


# Models 
class Patient(Base):
    __tablename__ = "patients"
    id                 = Column(String(50), primary_key=True, default=new_patient_id)
    name               = Column(String(100), nullable=False)
    age                = Column(Integer, nullable=False)
    gender             = Column(String(10), nullable=False)
    weight             = Column(Float, nullable=True)
    height             = Column(Float, nullable=True)
    diagnosis          = Column(String(200), nullable=True)
    affected_body_part = Column(String(100), nullable=True)
    doctor_name        = Column(String(100), nullable=True)
    therapist_name     = Column(String(100), nullable=True)
    phone              = Column(String(20), nullable=True)
    email              = Column(String(100), nullable=True)
    external_id        = Column(String(100), nullable=True, index=True)  # ID from an external system (e.g. MedNova); nullable since not every patient will have one
    # users.id of the doctor/therapist who registered this patient. Every clinical
    # query is scoped to this (services/ownership.py), so each user only ever sees
    # their own patients + sessions. Plain indexed column (no FK) so the startup
    # auto-ALTER in database.py can add it to an existing table. NULL = legacy
    # row from before ownership existed -> hidden until run: python assign_owner.py <email>
    owner_id           = Column(String(50), nullable=True, index=True)
    medical_history    = Column(Text, nullable=True)
    previous_injury    = Column(Text, nullable=True)
    current_treatment  = Column(Text, nullable=True)
    exercise_plan      = Column(Text, nullable=True)
    photo              = Column(LargeBinary().with_variant(LONGBLOB, "mysql"), nullable=True)
    date_created       = Column(DateTime, default=func.now())
    is_active          = Column(Boolean, default=True)
    # Consent to keep the patient's body/hand keypoints (services/keypoints) for
    # later therapist labelling + ML. Default False: nothing is recorded until a
    # doctor/therapist explicitly records the patient's consent. Changed only via
    # POST /api/patients/{id}/keypoint-consent, never by the generic update form.
    keypoint_consent    = Column(Boolean, nullable=False, default=False)
    keypoint_consent_at = Column(DateTime, nullable=True)
    keypoint_consent_by = Column(String(50), nullable=True)   # users.id who recorded it
    sessions = relationship("SessionModel", back_populates="patient", cascade="all, delete-orphan")


class SessionModel(Base):
    __tablename__ = "sessions"
    id                  = Column(String(50), primary_key=True, default=new_session_id)
    patient_id          = Column(String(50), ForeignKey("patients.id"), nullable=False)
    exercise_type       = Column(String(100), nullable=False)
    start_time          = Column(DateTime, default=_utcnow)
    end_time            = Column(DateTime, nullable=True)
    duration_seconds    = Column(Integer, nullable=True)
    total_reps          = Column(Integer, default=0)
    completed_reps      = Column(Integer, default=0)
    accuracy_percentage = Column(Float, default=0.0)
    average_rom         = Column(Float, default=0.0)
    incorrect_movements = Column(Integer, default=0)
    stability_score     = Column(Float, default=0.0)
    balance_score       = Column(Float, default=0.0)
    movement_smoothness = Column(Float, default=0.0)
    fatigue_estimation  = Column(Float, default=0.0)
    recovery_score      = Column(Float, default=0.0)
    session_data        = Column(JSON, nullable=True)
    patient          = relationship("Patient", back_populates="sessions")
    joint_angles     = relationship("JointAngle", back_populates="session", cascade="all, delete-orphan")
    exercise_results = relationship("ExerciseResult", back_populates="session", cascade="all, delete-orphan")


class JointAngle(Base):
    __tablename__ = "joint_angles"
    id           = Column(Integer, primary_key=True, autoincrement=True)
    session_id   = Column(String(50), ForeignKey("sessions.id"), nullable=False)
    timestamp    = Column(DateTime, default=func.now())
    joint_name   = Column(String(50), nullable=False)
    angle_value  = Column(Float, nullable=False)
    target_angle = Column(Float, nullable=True)
    deviation    = Column(Float, nullable=True)
    is_correct   = Column(Boolean, default=True)
    session = relationship("SessionModel", back_populates="joint_angles")


class ExerciseResult(Base):
    __tablename__ = "exercise_results"
    id                 = Column(Integer, primary_key=True, autoincrement=True)
    session_id         = Column(String(50), ForeignKey("sessions.id"), nullable=False)
    exercise_name      = Column(String(100), nullable=False)
    repetition_number  = Column(Integer, nullable=False)
    accuracy           = Column(Float, default=0.0)
    rom_achieved       = Column(Float, default=0.0)
    speed              = Column(Float, default=0.0)
    hold_duration      = Column(Float, default=0.0)
    compensation_score = Column(Float, default=0.0)
    is_completed       = Column(Boolean, default=False)
    feedback           = Column(Text, nullable=True)
    timestamp          = Column(DateTime, default=func.now())
    session = relationship("SessionModel", back_populates="exercise_results")


class Report(Base):
    __tablename__ = "reports"
    id             = Column(Integer, primary_key=True, autoincrement=True)
    patient_id     = Column(String(50), ForeignKey("patients.id"), nullable=False)
    report_type    = Column(String(50), nullable=False)
    generated_date = Column(DateTime, default=_utcnow)
    file_path      = Column(String(200), nullable=True)
    report_data    = Column(JSON, nullable=True)


class Setting(Base):
    __tablename__ = "settings"
    id          = Column(Integer, primary_key=True, autoincrement=True)
    key         = Column(String(50), unique=True, nullable=False)
    value       = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    updated_at  = Column(DateTime, default=func.now(), onupdate=func.now())


class History(Base):
    __tablename__ = "history"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(String(50), ForeignKey("patients.id"), nullable=False)
    action     = Column(String(100), nullable=False)
    details    = Column(Text, nullable=True)
    timestamp  = Column(DateTime, default=func.now())


# ── Auth ─────────────────────────────────────────────────────────────────
# role   : "admin" | "doctor" | "therapist"          (services/auth/roles.py)
# status : "pending" | "approved" | "rejected" | "suspended"
# All auth timestamps that get compared in Python (locked_until, expires_at,
# used_at) are naive UTC, written explicitly by services/auth/security.utcnow().
class User(Base):
    __tablename__ = "users"
    id                    = Column(String(50), primary_key=True, default=new_user_id)
    full_name             = Column(String(100), nullable=False)
    email                 = Column(String(150), nullable=False, unique=True, index=True)
    phone                 = Column(String(20), nullable=True)
    specialization        = Column(String(100), nullable=True)
    password_hash         = Column(String(255), nullable=False)
    role                  = Column(String(20), nullable=False)
    status                = Column(String(20), nullable=False, default="pending")
    failed_login_attempts = Column(Integer, default=0)
    locked_until          = Column(DateTime, nullable=True)
    last_login            = Column(DateTime, nullable=True)
    date_created          = Column(DateTime, default=func.now())
    approved_at           = Column(DateTime, nullable=True)
    approved_by           = Column(String(50), nullable=True)   # admin's users.id


# ── Support tickets ──────────────────────────────────────────────────────
# Raised by any clinical user (doctor/therapist), handled by an admin.
TICKET_STATUSES = ("open", "in_progress", "resolved", "closed")


class Ticket(Base):
    __tablename__ = "tickets"
    id             = Column(Integer, primary_key=True, autoincrement=True)
    user_id        = Column(String(50), ForeignKey("users.id"), nullable=False, index=True)
    subject        = Column(String(150), nullable=False)
    message        = Column(Text, nullable=False)
    status         = Column(String(20), nullable=False, default="open")
    admin_response = Column(Text, nullable=True)
    handled_by     = Column(String(50), nullable=True)   # admin's users.id
    created_at     = Column(DateTime, default=func.now())
    updated_at     = Column(DateTime, default=func.now(), onupdate=func.now())
    resolved_at    = Column(DateTime, nullable=True)
    user = relationship("User")


class PasswordResetToken(Base):
    """One-time password reset link. Only the SHA-256 hash of the token is
    stored — the raw token exists only in the emailed link."""
    __tablename__ = "password_reset_tokens"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    user_id    = Column(String(50), ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False, unique=True)
    expires_at = Column(DateTime, nullable=False)
    used_at    = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=func.now())


class PendingSignup(Base):
    """A registration in flight, waiting on its OTP (registration_otp/service.py).
    Nothing here becomes a real User until the code is verified. One row per
    email — re-registering the same email while a row exists refreshes it."""
    __tablename__ = "pending_signups"
    id              = Column(Integer, primary_key=True, autoincrement=True)
    email           = Column(String(150), nullable=False, unique=True, index=True)
    full_name       = Column(String(100), nullable=False)
    phone           = Column(String(20), nullable=True)
    specialization  = Column(String(100), nullable=True)
    password_hash   = Column(String(255), nullable=False)
    role            = Column(String(20), nullable=False)
    otp_hash        = Column(String(64), nullable=False)
    otp_expires_at  = Column(DateTime, nullable=False)
    otp_attempts    = Column(Integer, nullable=False, default=0)
    last_sent_at    = Column(DateTime, nullable=False)
    created_at      = Column(DateTime, default=func.now())


# ── Keypoint labelling (Stage 2a) ────────────────────────────────────────
# One row = one labelled segment (usually one repetition) of a saved keypoint recording.
# start_frame is inclusive, end_frame exclusive (Python slice style), so they match the
# `index` values returned by /api/recordings/{patient}/{recording}/series. The recording
# itself lives on disk (services/keypoints); recording_id / patient_id are plain indexed
# columns with no FK. Rows are deleted together with the recording (consent withdrawal,
# abandoned-recording purge) - see services/keypoints/lifecycle.py.
# label : id from services/labeling/label_definitions.json; tags : list of tag ids.
class RecordingLabel(Base):
    __tablename__ = "recording_labels"
    id           = Column(Integer, primary_key=True, autoincrement=True)
    recording_id = Column(String(50), nullable=False, index=True)
    patient_id   = Column(String(50), nullable=False, index=True)
    labeler_id   = Column(String(50), nullable=False, index=True)   # users.id
    start_frame  = Column(Integer, nullable=False)
    end_frame    = Column(Integer, nullable=False)
    rep_index    = Column(Integer, nullable=True)
    label        = Column(String(30), nullable=False)
    tags         = Column(JSON, nullable=True)
    note         = Column(Text, nullable=True)
    defs_version = Column(String(30), nullable=False)
    created_at   = Column(DateTime, default=func.now())
    updated_at   = Column(DateTime, default=func.now(), onupdate=func.now())
    __table_args__ = (Index("ix_recording_labels_rec_labeler", "recording_id", "labeler_id"),)


# ── ML dataset (Stage 2d) ────────────────────────────────────────────────
# One row = one labelled segment, stored automatically when a RecordingLabel is saved
# (services/labeling/dataset_store.py) and removed when that label goes away. `unusable`
# labels are never stored. `data` is a compressed .npz of the segment's keypoint arrays
# (t, detected, focus, reps, angle, pose|hands). The patient is only a salted hash
# (`subject`), so the dataset carries no direct identifier; consent withdrawal and recording
# purge delete rows through that hash. label_id points at recording_labels.id (no FK).
class DatasetSample(Base):
    __tablename__ = "dataset_samples"
    id             = Column(Integer, primary_key=True, autoincrement=True)
    label_id       = Column(Integer, nullable=False, unique=True)
    recording_id   = Column(String(50), nullable=False, index=True)
    subject        = Column(String(64), nullable=False, index=True)
    labeler_id     = Column(String(50), nullable=False, index=True)
    kind           = Column(String(10), nullable=False)
    exercise       = Column(String(100), nullable=True)
    mode           = Column(String(20), nullable=True)
    side           = Column(String(10), nullable=True)
    fps            = Column(Float, nullable=True)
    start_frame    = Column(Integer, nullable=False)
    end_frame      = Column(Integer, nullable=False)
    n_frames       = Column(Integer, nullable=False)
    rep_index      = Column(Integer, nullable=True)
    label          = Column(String(30), nullable=False)
    tags           = Column(JSON, nullable=True)
    note           = Column(Text, nullable=True)
    defs_version   = Column(String(30), nullable=False)
    detected_ratio = Column(Float, nullable=True)
    data           = Column(LargeBinary().with_variant(LONGBLOB, "mysql"), nullable=False)
    created_at     = Column(DateTime, default=func.now())
    updated_at     = Column(DateTime, default=func.now(), onupdate=func.now())
    __table_args__ = (Index("ix_dataset_samples_label_kind", "label", "kind"),)