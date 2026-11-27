"""平滑档位状态与盲评申请。"""

from sqlalchemy import JSON, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class SmoothingTierState(Base):
    """当前现用平滑档。单例表只保留 id=1 一行，换档在临界区内改写。

    ``generation`` 每次真正换档时加一，用来判断某次申请的现用档是否已被换走
    （即便之后又换回来，世代也已不同，本次只留档）。
    """

    __tablename__ = 'smoothing_tier_state'

    id: Mapped[int] = mapped_column(primary_key=True)
    weight: Mapped[int] = mapped_column(Integer)
    generation: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[str] = mapped_column(String(32))
    updated_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)


class TierApplication(Base):
    """一次换档申请。创建时冻结现用档、备选档与两档盲评分数。"""

    __tablename__ = 'tier_applications'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    status: Mapped[str] = mapped_column(String(16), index=True)
    incumbent_weight: Mapped[int] = mapped_column(Integer)
    candidate_weight: Mapped[int] = mapped_column(Integer)
    incumbent_generation: Mapped[int] = mapped_column(Integer, default=0)
    selection: Mapped[dict] = mapped_column(JSON)
    reference: Mapped[list] = mapped_column(JSON)
    reference_checksum: Mapped[str] = mapped_column(String(64))
    outcome: Mapped[str | None] = mapped_column(String(32), nullable=True)
    decision: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    completed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    withdrawn_at: Mapped[str | None] = mapped_column(String(32), nullable=True)


class TierBatch(Base):
    """申请内的一个盲评批。标签在揭盲前不落库、不下发。

    ``active_key`` 在未撤回时等于批号，撤回后置空；唯一约束保证并发申请
    同一批号只有一份整组开评，重传仍认批号。
    """

    __tablename__ = 'tier_batches'
    __table_args__ = (
        UniqueConstraint('application_id', 'batch_id', name='uq_tier_batch_application'),
        UniqueConstraint('active_key', name='uq_tier_batch_active_batch'),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey('tier_applications.id'), index=True)
    batch_id: Mapped[str] = mapped_column(String(64), index=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default='registered')
    pieces: Mapped[list] = mapped_column(JSON)
    scores: Mapped[dict] = mapped_column(JSON)
    labels: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    active_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    unveiled_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
