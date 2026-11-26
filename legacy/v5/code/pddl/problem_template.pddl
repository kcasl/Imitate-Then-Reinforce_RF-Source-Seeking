;; Instantiated per episode by ADWANavigationEnv.reset(split, difficulty).
;; Objects / init / geo-remaining are privileged (teacher + evaluator).
;; The policy never sees them.

(define (problem adwa-episode)
  (:domain rf-indoor-source-seeking)
  (:objects robot - agent)
  (:init
    (not (terminal robot))
    (not (in-goal robot))
    (not (collision robot))
    (not (graze robot))
    (not (go-command robot))
    (not (stop-command robot))
    (teacher-visible robot)
    (= (step-count robot) 0)
    (= (max-steps robot) 300)
    (= (reward robot) 0)
    ;; heading, intensity, geo-remaining assigned at spawn
  )
  (:goal (and (terminal robot) (in-goal robot)))
  (:metric minimize (step-count robot))
)
