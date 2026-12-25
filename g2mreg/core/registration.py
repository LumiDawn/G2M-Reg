from __future__ import annotations

from g2mreg.core.refinement import Phase5AMatcher

EVIDENCE_BATCH_SIZE = 12
INITIAL_BATCH_SIZE = 8

class G2MReg(Phase5AMatcher):

    def configure_phase6(self, profile: bool = True) -> None:
        super().configure_phase5(profile, INITIAL_BATCH_SIZE)
        self.accel_detail_batch_size = EVIDENCE_BATCH_SIZE
        self.accel_backend = "phase6-global-detail-batch12"
        self.last_phase6_fallback = False
        self.last_phase6_fast_margin = None
