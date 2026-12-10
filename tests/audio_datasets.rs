use std::{fs, path::PathBuf};
use xiyiml::datasets::audio::{
    MixTask, SpeechSplit, cmu_arctic, libri_mix, libri_tts, ljspeech, read_wav, speech_commands,
    yesno,
};
use xiyiml::{DType, Result};

struct Temp(PathBuf);

#[test]
fn corpus_manifests_decode_paired_wav_and_labels() -> Result<()> {
    use xiyiml::datasets::{Split, audio::*};
    let t = Temp::new("extra");
    let write = |rel: &str, data: &[u8]| {
        let p = t.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap()
    };
    let source = wav(16, 1, 1, &[1, 0, 2, 0]);
    write("data/train_data.csv",b",path,speakerId,transcription,action,object,location\n0,wavs/speakers/1/a.wav,1,\"hi, there\",turn,lamp,kitchen\n");
    write("wavs/speakers/1/a.wav", &source);
    let fluent = fluent_speech_commands(&t.0, SpeechSplit::Training)?;
    assert_eq!(fluent.get(0)?.1.transcript, "hi, there");
    write("scoring/language_key_dev.lst", b"xxx/queries/a.wav czech\n");
    let mut low = source.clone();
    let fmt = low.windows(4).position(|x| x == b"fmt ").unwrap();
    low[fmt + 12..fmt + 16].copy_from_slice(&8000u32.to_le_bytes());
    low[fmt + 16..fmt + 20].copy_from_slice(&16000u32.to_le_bytes());
    write("queries/a.wav", &low);
    assert_eq!(
        quesst14(&t.0, QuesstSet::Development, Some("czech"))?
            .get(0)?
            .0
            .sample_rate,
        8000
    );
    write("scoring/language_key_dev.lst", b"xxx/../escape.wav czech\n");
    assert!(quesst14(&t.0, QuesstSet::Development, None).is_err());
    write(
        "configurations/test_ch_log.txt",
        b"header\np1_001.wav\tmic\t3\n",
    );
    write("clean_testset_wav_16k/p1_001.wav", &source);
    write("device-recorded_testset_wav_16k/p1_001.wav", &source);
    assert_eq!(dr_vctk(&t.0, Split::Test)?.get(0)?.2.channel, 3);
    write(
        "dict",
        b";;; ignored\nWORD  W ER1 D\nWORD(2)  W ER0 D\n!EXCLAMATION-POINT  EH1\n\xC9  EY1\n",
    );
    write("symbols", b"ER1\nEY1\n");
    let cmu = cmudict(t.0.join("dict"), t.0.join("symbols"), false)?;
    assert_eq!(cmu.entries[1].0, "WORD");
    assert_eq!(cmu.entries[2].0, "!");
    assert_eq!(cmu.entries[3].0, "É");
    assert_eq!(cmu.symbols.len(), 2);
    let mut track = source.clone();
    track[fmt + 12..fmt + 16].copy_from_slice(&44100u32.to_le_bytes());
    track[fmt + 16..fmt + 20].copy_from_slice(&88200u32.to_le_bytes());
    for name in ["bass", "drums", "other", "vocals"] {
        write(&format!("train/Track/{name}.wav"), &track);
    }
    assert_eq!(
        musdb_hq(&t.0, MusdbSplit::Train, &[])?.get(0)?.shape(),
        [4, 1, 2]
    );
    write(
        "Session1/dialog/EmoEvaluation/s1_impro.txt",
        b"[0-1]\tspk_001\tneu\t[1,2,3]\n",
    );
    write("Session1/sentences/wav/dialog/spk_001.wav", &source);
    assert_eq!(
        iemocap(&t.0, &[1], DialogKind::Improvised)?.get(0)?.1.label,
        "neu"
    );
    Ok(())
}

#[test]
fn voxceleb_reads_official_split_codes_and_verification_pair_order() -> Result<()> {
    use xiyiml::datasets::audio::{voxceleb1_identification, voxceleb1_verification};
    let dir = Temp::new("vox");
    let a = "id10006/clip-a/00003.wav";
    let b = "id10191/clip-b/00001.wav";
    let root = dir.0.join("wav");
    for file in [a, b] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, wav(16, 1, 1, &[0; 4]))?;
    }
    let iden = dir.0.join("iden_split.txt");
    let veri = dir.0.join("veri_test.txt");
    fs::write(&iden, format!("1 {b}\n1 {a}\n2 {a}\n3 {b}\n"))?;
    fs::write(&veri, format!("0 {b} {a}\n1 {a} {a}\n"))?;
    let train = voxceleb1_identification(&root, &iden, SpeechSplit::Training)?;
    assert_eq!(train.len(), 2);
    assert_eq!(train.get(0)?.1.speaker_id, 6);
    assert_eq!(train.get(1)?.1.file_id, "id10191-clip-b-00001");
    assert_eq!(
        voxceleb1_identification(&root, &iden, SpeechSplit::Testing)?
            .get(0)?
            .1
            .speaker_id,
        191
    );
    assert_eq!(
        voxceleb1_identification(&root, &iden, SpeechSplit::Validation)?.len(),
        1
    );
    let pairs = voxceleb1_verification(&root, &veri)?;
    assert_eq!(pairs.len(), 2);
    let (first, second, pair) = pairs.get(0)?;
    assert!(!pair.same_speaker);
    assert_eq!(pair.first_id, "id10191-clip-b-00001");
    assert_eq!(pair.second_id, "id10006-clip-a-00003");
    assert_eq!(first.samples.shape(), second.samples.shape());
    assert!(pairs.get(1)?.2.same_speaker);
    fs::write(&veri, format!("1 {a} id10006/../00003.wav\n"))?;
    assert!(voxceleb1_verification(&root, &veri).is_err());
    Ok(())
}

#[test]
fn libri_tts_loads_text_sidecars_and_mix_validates_source_audio() -> Result<()> {
    let dir = Temp::new("libri");
    let chapter = dir.0.join("14/21");
    fs::create_dir_all(&chapter)?;
    let file = chapter.join("14_21_00003_00000.wav");
    fs::write(&file, wav(16, 1, 1, &[0; 4]))?;
    let tts = libri_tts(&dir.0)?;
    assert_eq!(tts.len(), 1);
    assert_eq!(tts.metadata(0)?.1.chapter_id, 21);
    assert!(tts.get(0).is_err());
    fs::write(file.with_extension("original.txt"), "1 utterance\r\n")?;
    fs::write(file.with_extension("normalized.txt"), "One utterance\n")?;
    let (_, item, texts) = tts.get(0)?;
    assert_eq!(item.utterance_id, "14_21_00003_00000");
    assert_eq!(texts.transcript, "1 utterance\n");
    assert_eq!(texts.normalized_transcript, "One utterance\n");

    for sub in ["s1", "s2", "s3", "mix_clean", "mix_both", "mix_single"] {
        let folder = dir.0.join(sub);
        fs::create_dir_all(&folder)?;
        fs::write(folder.join("utt.wav"), wav(16, 1, 1, &[0; 4]))?;
    }
    for (task, directory, count) in [
        (MixTask::SeparateClean, "mix_clean", 3),
        (MixTask::SeparateNoisy, "mix_both", 3),
        (MixTask::EnhanceBoth, "mix_both", 1),
        (MixTask::EnhanceSingle, "mix_single", 3),
    ] {
        let d = libri_mix(&dir.0, 3, 16000, task)?;
        assert_eq!(d.len(), 1);
        assert_eq!(d.metadata(0)?.0, dir.0.join(directory).join("utt.wav"));
        assert_eq!(d.get(0)?.1.len(), count);
    }
    fs::write(dir.0.join("s1/utt.wav"), wav(16, 1, 1, &[0; 6]))?;
    assert!(
        libri_mix(&dir.0, 2, 16000, MixTask::SeparateClean)?
            .get(0)
            .is_err()
    );
    assert!(
        libri_mix(&dir.0, 2, 8000, MixTask::EnhanceBoth)?
            .get(0)
            .is_err()
    );
    Ok(())
}

impl Temp {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("xiyi audio {name} {}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wav(bits: u16, encoding: u16, channels: u16, pcm: &[u8]) -> Vec<u8> {
    let width = bits / 8 * channels;
    let mut bytes = b"RIFF\0\0\0\0WAVEJUNK\x01\0\0\0X\0fmt \x10\0\0\0".to_vec();
    bytes.extend(encoding.to_le_bytes());
    bytes.extend(channels.to_le_bytes());
    bytes.extend(16_000u32.to_le_bytes());
    bytes.extend((16_000u32 * u32::from(width)).to_le_bytes());
    bytes.extend(width.to_le_bytes());
    bytes.extend(bits.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((pcm.len() as u32).to_le_bytes());
    bytes.extend(pcm);
    if pcm.len() % 2 == 1 {
        bytes.push(0);
    }
    let size = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    bytes
}

#[test]
fn wav_decodes_channels_encodings_padding_and_invalid_lengths() -> Result<()> {
    let dir = Temp::new("wav");
    let path = dir.0.join("recording");
    let stereo = wav(16, 1, 2, &[0, 128, 0, 32, 0, 0, 0, 64]);
    fs::write(&path, &stereo)?;
    let wave = read_wav(&path)?;
    assert_eq!(wave.samples.dtype(), DType::F32);
    assert_eq!(wave.samples.shape(), [2, 2]);
    assert_eq!(wave.samples.data(), [-1., 0., 0.25, 0.5]);
    assert_eq!(wave.sample_rate, 16_000);
    for (bits, enc, data, values) in [
        (8, 1, vec![0, 128, 192], vec![-1., 0., 0.5]),
        (24, 1, vec![0, 0, 128, 0, 0, 64], vec![-1., 0.5]),
        (32, 1, vec![0, 0, 0, 128, 0, 0, 0, 64], vec![-1., 0.5]),
        (32, 3, 0.625f32.to_le_bytes().to_vec(), vec![0.625]),
    ] {
        fs::write(&path, wav(bits, enc, 1, &data))?;
        assert_eq!(read_wav(&path)?.samples.data(), values);
    }
    for bad in [
        stereo[..stereo.len() - 1].to_vec(),
        wav(16, 1, 2, &[0; 3]),
        wav(16, 6, 1, &[0; 2]),
        b"fLaC".to_vec(),
    ] {
        fs::write(&path, bad)?;
        assert!(read_wav(&path).is_err());
    }
    Ok(())
}

#[test]
fn speechcommands_respects_official_order_exclusion_and_metadata() -> Result<()> {
    let dir = Temp::new("commands");
    for label in ["on", "up", "_background_noise_"] {
        fs::create_dir_all(dir.0.join(label))?;
    }
    let names = [
        "on/b_nohash_0.wav",
        "up/a_nohash_1.wav.wav",
        "on/c_nohash_0.wav",
        "up/d_nohash_2.wav",
        "_background_noise_/f_nohash_0.wav",
        "on/nonutterance.wav",
    ];
    for file in names {
        fs::write(dir.0.join(file), wav(16, 1, 1, &[0; 4]))?;
    }
    fs::write(
        dir.0.join("validation_list.txt"),
        format!("{}\r\n{}\r\n", names[1], names[0]),
    )?;
    fs::write(dir.0.join("testing_list.txt"), names[2])?;
    let valid = speech_commands(&dir.0, SpeechSplit::Validation)?;
    assert_eq!(valid.len(), 2);
    assert_eq!(valid.metadata(0)?.1.speaker_id, "a");
    assert_eq!(valid.get(0)?.1.utterance_number, 1);
    assert_eq!(valid.get(1)?.1.label, "on");
    assert_eq!(speech_commands(&dir.0, SpeechSplit::All)?.len(), 4);
    assert_eq!(
        speech_commands(&dir.0, SpeechSplit::Testing)?
            .get(0)?
            .1
            .speaker_id,
        "c"
    );
    let train = speech_commands(&dir.0, SpeechSplit::Training)?;
    assert_eq!(train.len(), 1);
    assert_eq!(train.get(0)?.1.speaker_id, "d");
    assert!(train.get(1).is_err());
    fs::write(dir.0.join("testing_list.txt"), "../escape.wav\n")?;
    assert!(speech_commands(&dir.0, SpeechSplit::Testing).is_err());
    Ok(())
}

#[test]
fn yesno_ljspeech_and_arctic_preserve_labels_and_transcripts() -> Result<()> {
    let dir = Temp::new("corpora");
    let sound = wav(16, 1, 1, &[0; 4]);
    fs::write(dir.0.join("1_1_1_1_0_0_0_0.wav"), &sound)?;
    fs::write(dir.0.join("0_1_0_1_0_0_0_1.wav"), &sound)?;
    let yn = yesno(&dir.0)?;
    assert_eq!(yn.len(), 2);
    assert_eq!(*yn.get(0)?.1, [0, 1, 0, 1, 0, 0, 0, 1]);
    fs::write(dir.0.join("1_0.wav"), &sound)?;
    assert!(yesno(&dir.0).is_err());
    fs::create_dir_all(dir.0.join("wavs"))?;
    fs::write(dir.0.join("wavs/LJ001-0001.wav"), &sound)?;
    fs::write(dir.0.join("metadata.csv"), "LJ001-0001|A 5!|A five!\r\n")?;
    let lj = ljspeech(&dir.0)?;
    assert_eq!(lj.get(0)?.1.normalized_transcript, "A five!");
    assert_eq!(lj.metadata(0)?.1.transcript, "A 5!");
    fs::write(dir.0.join("metadata.csv"), "../outside|bad|bad\n")?;
    assert!(ljspeech(&dir.0).is_err());
    fs::create_dir_all(dir.0.join("wav"))?;
    fs::create_dir_all(dir.0.join("etc"))?;
    fs::write(dir.0.join("wav/arctic_a0001.wav"), sound)?;
    fs::write(
        dir.0.join("etc/txt.done.data"),
        "( arctic_a0001 \"One short utterance.\" )\n",
    )?;
    let arctic = cmu_arctic(&dir.0)?;
    assert_eq!(arctic.get(0)?.1.utterance_id, "a0001");
    assert_eq!(arctic.get(0)?.1.transcript, "One short utterance.");
    Ok(())
}
