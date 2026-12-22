//! Singleflight for identical sealed queries, as a pure state machine (spec `08`, section 7.1).
//! `localrsi-data-fabric` executes the actions; nothing here waits, locks or runs a query.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flight {
    Flying { generation: u64, waiters: u32 },
    Cancelling { generation: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEvent {
    /// `fresh` comes from a counter that never repeats.
    Join {
        fresh: u64,
    },
    Leave {
        generation: u64,
    },
    Landed {
        generation: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightAction {
    None,
    Wait { generation: u64 },
    Start { generation: u64 },
    Cancel { generation: u64 },
}

/// `None` means that no entry exists for the key.
#[must_use]
pub fn step(flight: Option<Flight>, event: FlightEvent) -> (Option<Flight>, FlightAction) {
    match (flight, event) {
        (None | Some(Flight::Cancelling { .. }), FlightEvent::Join { fresh }) => (
            Some(Flight::Flying {
                generation: fresh,
                waiters: 1,
            }),
            FlightAction::Start { generation: fresh },
        ),
        (
            Some(Flight::Flying {
                generation,
                waiters,
            }),
            FlightEvent::Join { .. },
        ) => (
            Some(Flight::Flying {
                generation,
                waiters: waiters.saturating_add(1),
            }),
            FlightAction::Wait { generation },
        ),
        (
            Some(Flight::Flying {
                generation,
                waiters,
            }),
            FlightEvent::Leave { generation: left },
        ) if left == generation => {
            if waiters > 1 {
                (
                    Some(Flight::Flying {
                        generation,
                        waiters: waiters - 1,
                    }),
                    FlightAction::None,
                )
            } else {
                (
                    Some(Flight::Cancelling { generation }),
                    FlightAction::Cancel { generation },
                )
            }
        }
        (
            Some(Flight::Flying { generation, .. } | Flight::Cancelling { generation }),
            FlightEvent::Landed { generation: landed },
        ) if landed == generation => (None, FlightAction::None),
        // A stale generation, or a leave of a flight that is already being cancelled.
        (unchanged, _) => (unchanged, FlightAction::None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row of the table in spec `08`, section 7.1.
    #[test]
    fn follows_the_transition_table() {
        use FlightAction as A;
        use FlightEvent as E;
        let flying = |generation, waiters| {
            Some(Flight::Flying {
                generation,
                waiters,
            })
        };
        let cancelling = |generation| Some(Flight::Cancelling { generation });
        let rows = [
            (
                None,
                E::Join { fresh: 7 },
                flying(7, 1),
                A::Start { generation: 7 },
            ),
            (
                flying(1, 1),
                E::Join { fresh: 7 },
                flying(1, 2),
                A::Wait { generation: 1 },
            ),
            (
                flying(1, 2),
                E::Leave { generation: 1 },
                flying(1, 1),
                A::None,
            ),
            (
                flying(1, 1),
                E::Leave { generation: 1 },
                cancelling(1),
                A::Cancel { generation: 1 },
            ),
            (flying(1, 3), E::Landed { generation: 1 }, None, A::None),
            (
                cancelling(1),
                E::Join { fresh: 7 },
                flying(7, 1),
                A::Start { generation: 7 },
            ),
            (cancelling(1), E::Landed { generation: 1 }, None, A::None),
            (
                flying(7, 1),
                E::Leave { generation: 1 },
                flying(7, 1),
                A::None,
            ),
            (
                flying(7, 1),
                E::Landed { generation: 1 },
                flying(7, 1),
                A::None,
            ),
            (None, E::Landed { generation: 1 }, None, A::None),
        ];
        for (flight, event, next, action) in rows {
            assert_eq!(step(flight, event), (next, action), "{flight:?} {event:?}");
        }
    }
}
