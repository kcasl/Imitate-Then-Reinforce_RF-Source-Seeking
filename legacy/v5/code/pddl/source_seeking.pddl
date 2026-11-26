;; RF-only indoor source-seeking — protocol v5 (implementation contract).
;; Code in rfseek/ MUST match this file. Privileged BFS is LEGAL only as the
;; IL teacher. It is ILLEGAL in the observation, the RL reward, and dynamics.

(define (domain rf-indoor-source-seeking)
  (:requirements :strips :typing :fluents :negative-preconditions)

  (:types agent)

  (:predicates
    (terminal ?a - agent)
    (in-goal ?a - agent)
    (collision ?a - agent)
    (graze ?a - agent)
    (go-command ?a - agent)
    (stop-command ?a - agent)
    ;; Teacher-only. Never compiled into the policy observation.
    (teacher-visible ?a - agent)
    (bfs-aligned ?a - agent)
    (chord-free ?a - agent)
  )

  (:functions
    (heading ?a - agent)
    (step-count ?a - agent)
    (max-steps ?a - agent)
    (intensity ?a - agent)       ; log10 mean |H|^2 — in the observation
    (travel-frac ?a - agent)     ; realised ||Δp|| / 0.3 m, clipped to [0,1]
    (geo-remaining ?a - agent)   ; metres; teacher / eval SPL only
    (reward ?a - agent)
  )

  ;; ---------------------------------------------------------------------------
  ;; Action space. One env step realises exactly one of {TURN, FORWARD, STOP}.
  ;; Controller: STOP preempts GO. Policy heads are (theta, go, stop) but the
  ;; executed primitive is the PDDL action below, not a free product.
  ;; ---------------------------------------------------------------------------

  ;; Cue 1 — direction. Set RX ULA / body heading. No translation.
  ;; IL label theta* = geodesic look-ahead heading (teacher-visible).
  ;; IL loss  L_theta = Von Mises NLL(theta* | mu, kappa), masked on stop*=1.
  (:action turn
    :parameters (?a - agent)
    :precondition (and (not (terminal ?a))
                       (not (stop-command ?a))
                       (not (go-command ?a)))
    :effect (and (increase (step-count ?a) 1)
                 (not (collision ?a))
                 (not (graze ?a)))
  )

  ;; Cue 2 — forward. Translate 0.3 m along heading; wall-slide uses the
  ;; commanded heading tangent, NEVER the geodesic.
  ;; IL label go* = 1 iff (not in-goal) AND |wrap(theta*-psi)| ≤ 35 deg
  ;;              AND the 0.3 m chord is free.
  ;; IL loss  L_go = BCE(go_logit, go*) on frames with stop*=0 only.
  (:action forward
    :parameters (?a - agent)
    :precondition (and (not (terminal ?a))
                       (not (stop-command ?a))
                       (go-command ?a))
    :effect (and (increase (step-count ?a) 1))
  )

  ;; Cue 3 — stop. Terminal commit. Walking through the disc is not success.
  ;; IL label stop* = 1 iff in-goal.
  ;; in-goal := geodesic ≤ 1 m (Anderson Rec. 2 / MAGNet). STOP is required
  ;; for success; geodesic already rejects through-wall Euclidean proximity.
  ;; IL loss  L_stop = weighted BCE (positives × 15).
  (:action stop
    :parameters (?a - agent)
    :precondition (and (not (terminal ?a))
                       (stop-command ?a))
    :effect (and (terminal ?a)
                 (increase (step-count ?a) 1))
  )
)

;; -----------------------------------------------------------------------------
;; Observation (policy). Dim = 59. Nothing else.
;;   CSI 37 = log|H| 16 + angle/pi 16 + log svd 4 + mean power 1
;;   multipath 13 + last-collision 1 + prev (cos,sin,go) 3 + pose 5
;; NEVER: occupancy, source p*, d_geo, BFS path, LiDAR, wall range.
;; -----------------------------------------------------------------------------
;;
;; IL objective (DAgger). Labels always from the privileged teacher on the
;; visited state. Executed action may differ (beta-mix, STOP dwell).
;;
;;   L_IL = L_theta + L_go + L_stop
;;   L_theta = mean_{stop*=0} [ -log VM(theta* | mu, kappa) ]
;;   L_go    = mean_{stop*=0} [ w_go * BCE(go_logit, go*) ]
;;             w_go = 2 if go*=1 else 1   (FORWARD is rarer than TURN on NLOS)
;;   L_stop  = mean [ w_stop * BCE(stop_logit, stop*) ]
;;             w_stop = 15 if stop*=1 else 1
;;
;; Do NOT collapse (go, stop) into one heading head. Do NOT train L_theta or
;; L_go on stop*=1 frames (the executed primitive is STOP; heading/go are
;; undefined for the controller).
;;
;; SMT ablation. --no-memory replaces the length-16 transformer bank with a
;; 2-layer MLP on the current fused token z_t. Same CSI/pose/action encoders,
;; same three heads. This isolates scene memory from the IL loss.
;;
;; RL / PPO fine-tune. ONLY after IL clone quality is non-trivial.
;;   Reward (iota_BFS = 0):
;;     R = -0.01
;;         + 10 * I_succ
;;         - 0.5 * I_miss
;;         + 1.5 * (1-stop) * Δ intensity
;;         + go * (0.3 * travel-frac - 0.5 * I_col - 0.15 * I_graze)
;;   Forbidden in R: Δ d_geo, openness u, geodesic miss scale, BFS wall-slide.
;;   PPO trains actor_mu, kappa, critic. Encoder, SMT/FF, actor_go, actor_stop
;;   are frozen. BC term = 0.1 * L_IL on the DAgger buffer (keeps the three cues;
;;   coefficient 0.1 is the usual IL+FT range, not 1.0 which drowns PPO).
;;   Greedy STOP/GO at rollout (sample_stop=False): a random terminal miss
;;   wipes the episode.
;;
;; Success / SPL (evaluation, not part of R). Anderson et al. 2018:
;;   success = STOP AND geodesic(s) ≤ 1 m
;;   SPL = (1/N) Σ S_i * ℓ_i / max(p_i, ℓ_i)
;;   ℓ_i = geodesic start→source, p_i = realised travel (metres; TURN = 0)
;; -----------------------------------------------------------------------------
