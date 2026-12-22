//! FR-080 with damaged chunks.

use std::{path::Path, sync::Arc, time::Duration};

use localrsi_types::{cluster::RolloutPool as _, error::ClusterError};
use tokio_util::sync::CancellationToken;

use super::{common::*, rig::*};
use crate::{WorkerClient, broadcast_of};

/// Every file below `dir`, with temporary ones.
fn files(dir: &Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return vec![];
    };
    entries
        .map(|entry| entry.unwrap().path())
        .flat_map(|path| {
            if path.is_dir() {
                files(&path)
            } else {
                vec![path]
            }
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_chunk_is_rejected_and_leaves_nothing_on_disk() {
    let rig = Rig::new(TestClock::running()).await;
    let identity = rig.pair("mac-a").await;
    let project = rig.dir.path().join("mac-a");
    let backend = FakeBackend::new(project.clone(), 2, Duration::ZERO);
    let cancel = CancellationToken::new();
    let worker = tokio::spawn(crate::serve_worker(
        rig.coordinator.address(),
        identity.clone(),
        backend.clone(),
        m4_max(),
        cancel.clone(),
    ));

    // 3.5 chunks. Every transfer of chunk 2 has one flipped bit.
    let adapter = lora(&rig.dir.path().join("main"), 1, 3_670_016);
    let broadcast = broadcast_of(JOB, adapter.clone(), 2);
    assert_eq!(broadcast.chunks, 4);
    rig.coordinator.hub.core().damage = vec![2; 1_000];
    let publishing = rig.coordinator.publish(broadcast.clone());
    let watching = async {
        let hub = &rig.coordinator.hub;
        // Three failed attempts of the worker.
        eventually("retries", || hub.core().damage.len() <= 997).await;
        // And one of our own, to see the error.
        let client = WorkerClient::connect(rig.coordinator.address(), identity.clone())
            .await
            .unwrap();
        let bytes = client.fetch(&broadcast).await.unwrap();
        let installed = crate::adapters::install(&project, &adapter, &bytes);
        assert!(matches!(installed, Err(ClusterError::AdapterCorrupt)));

        assert_eq!(
            files(&project.join("adapters")),
            Vec::<std::path::PathBuf>::new()
        );
        assert!(backend.loaded.lock().unwrap().is_empty());
        assert_eq!(rig.coordinator.nodes()[0].adapter_version, 0);
        hub.core().damage.clear();
    };
    let (published, ()) = tokio::join!(publishing, watching);
    published.unwrap();

    let dir = project
        .join("adapters")
        .join(adapter.adapter_hash.to_string());
    let mut installed = files(&dir);
    installed.sort();
    assert_eq!(
        installed,
        [
            dir.join("adapter_model.safetensors"),
            dir.join("adapters.safetensors")
        ]
    );
    for file in installed {
        assert_eq!(std::fs::read(file).unwrap(), lora_file(3_670_016, 1));
    }
    assert_eq!(rig.coordinator.nodes()[0].adapter_version, 1);
    cancel.cancel();
    worker.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_transfer_resumes_at_any_chunk() {
    let rig = Rig::new(TestClock::frozen()).await;
    let worker = Arc::new(rig.connect("mac-a").await);
    let adapter = lora(&rig.dir.path().join("main"), 1, 2_500_000);
    let broadcast = broadcast_of(JOB, adapter, 2);
    let served = async {
        // The announcement is sent once the bytes are on offer.
        eventually("offer", || !rig.coordinator.broadcasts().is_empty()).await;
        let whole = worker.client.fetch(&broadcast).await.unwrap();
        assert_eq!(whole, lora_file(2_500_000, 1));
        let before = rig.coordinator.broadcasts()[0].payload_bytes;
        assert_eq!(before, broadcast.adapter.size_bytes);

        let mut assembler = crate::adapters::Assembler::new(&broadcast);
        assembler.push(0, &whole[..1 << 20]).unwrap();
        let rest = worker
            .client
            .fetch_rest(&broadcast, assembler)
            .await
            .unwrap();
        assert_eq!(rest, whole);
        let sent = rig.coordinator.broadcasts()[0].payload_bytes - before;
        assert_eq!(
            sent,
            broadcast.adapter.size_bytes - (1 << 20),
            "no chunk twice"
        );

        let beat = crate::proto::Heartbeat {
            adapter_version: 1,
            free_slots: 1,
            tokens_per_second: 0.0,
        };
        let message = crate::proto::WorkerMessage {
            message: Some(crate::proto::worker_message::Message::Heartbeat(beat)),
        };
        worker.up.send(message).await.unwrap();
    };
    let (published, ()) = tokio::join!(rig.coordinator.publish(broadcast.clone()), served);
    published.unwrap();
    assert_eq!(rig.coordinator.broadcasts()[0].confirmed, 1);
    assert!(rig.coordinator.nodes()[0].link_bytes_per_second > 0);
}
