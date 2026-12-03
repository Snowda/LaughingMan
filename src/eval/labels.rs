//! Head-box ground truth in MOT 1.1 form (CVAT's "MOT 1.1" export): one box per line,
//! `frame,id,x,y,w,h[,not_ignored[,class[,visibility]]]`, frames 1-based.

use std::collections::BTreeMap;
use std::str::FromStr;

use crate::detect::Bbox;
use crate::error::{Context as _, Error, Result};

/// One labelled head in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Label {
    pub id: u32,
    pub bbox: Bbox,
    pub is_ignored: bool,
    pub class: u32,
    pub visibility: f32,
}

/// Labels keyed by 1-based frame number.
pub type GroundTruth = BTreeMap<u32, Vec<Label>>;

/// Parses a whole MOT file. It skips a UTF-8 BOM and blank lines. An error names its 1-based line.
pub fn parse_mot(text: &str) -> Result<GroundTruth> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .try_fold(GroundTruth::new(), |mut gt, (i, line)| {
            let (frame, label) = parse_line(line).with_context(|| format!("labels line {}", i + 1))?;
            gt.entry(frame).or_default().push(label);
            Ok(gt)
        })
}

fn parse_line(line: &str) -> Result<(u32, Label)> {
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if fields.len() < 6 {
        return Err(Error::msg(format!("{} fields, MOT needs at least 6 (frame,id,x,y,w,h)", fields.len())));
    }
    let frame: u32 = field(&fields, 0, "frame", None)?;
    if frame == 0 {
        return Err(Error::msg("frame 0: MOT frames are 1-based"));
    }
    let [x, y, w, h]: [f32; 4] = [
        field(&fields, 2, "x", None)?,
        field(&fields, 3, "y", None)?,
        field(&fields, 4, "width", None)?,
        field(&fields, 5, "height", None)?,
    ];
    if !(w > 0.0 && h > 0.0) {
        return Err(Error::msg(format!("box {w}x{h}: width and height must be positive")));
    }
    let label: Label = Label {
        id: field(&fields, 1, "id", None)?,
        bbox: Bbox { x1: x, y1: y, x2: x + w, y2: y + h },
        is_ignored: field::<u32>(&fields, 6, "not_ignored", Some(1))? == 0,
        class: field(&fields, 7, "class", Some(1))?,
        visibility: field(&fields, 8, "visibility", Some(1.0))?,
    };
    Ok((frame, label))
}

/// Field `idx` parsed as `T`. An absent field gives `default`, or an error if there is none.
fn field<T>(fields: &[&str], idx: usize, name: &str, default: Option<T>) -> Result<T>
where
    T: FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match (fields.get(idx), default) {
        (Some(raw), _) => raw.parse::<T>().with_context(|| format!("{name} {raw:?}")),
        (None, Some(value)) => Ok(value),
        (None, None) => Err(Error::msg(format!("missing {name}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::{GroundTruth, Label, parse_mot};
    use crate::detect::Bbox;
    use crate::error::Result;

    fn only(gt: &GroundTruth, frame: u32) -> Option<Label> {
        gt.get(&frame).and_then(|labels| labels.first().copied())
    }

    fn error_of(text: &str) -> Option<String> {
        parse_mot(text).err().map(|e| e.to_string())
    }

    #[test]
    fn six_fields_take_the_defaults() -> Result<()> {
        let gt: GroundTruth = parse_mot("3,7,10,20,30,40\n")?;
        let want: Label = Label {
            id: 7,
            bbox: Bbox { x1: 10.0, y1: 20.0, x2: 40.0, y2: 60.0 },
            is_ignored: false,
            class: 1,
            visibility: 1.0,
        };
        assert_eq!(only(&gt, 3), Some(want), "x,y,w,h become corners; not_ignored, class, visibility default");
        Ok(())
    }

    #[test]
    fn a_cvat_line_keeps_every_column() -> Result<()> {
        let gt: GroundTruth = parse_mot("1,2,5.5,6,10,12,0,3,0.25")?;
        let label: Option<Label> = only(&gt, 1);
        assert_eq!(label.map(|l| (l.is_ignored, l.class)), Some((true, 3)), "not_ignored 0 marks an ignore region");
        assert_eq!(label.map(|l| l.visibility.to_bits()), Some(0.25f32.to_bits()), "visibility kept");
        Ok(())
    }

    #[test]
    fn labels_group_by_frame_and_blank_lines_are_skipped() -> Result<()> {
        let gt: GroundTruth = parse_mot("\u{feff}1,1,0,0,4,4\n\n  \n1,2,8,8,4,4\n2,1,0,0,4,4\n")?;
        assert_eq!(gt.get(&1).map(Vec::len), Some(2), "two heads in frame 1");
        assert_eq!(gt.get(&2).map(Vec::len), Some(1), "one head in frame 2");
        assert_eq!(gt.len(), 2, "no entry for blank lines");
        Ok(())
    }

    #[test]
    fn each_rejection_names_its_line_and_cause() {
        assert_eq!(
            error_of("1,1,0,0,4,4\n1,1,0,0").as_deref(),
            Some("labels line 2: 4 fields, MOT needs at least 6 (frame,id,x,y,w,h)"),
            "short line"
        );
        assert_eq!(error_of("0,1,0,0,4,4").as_deref(), Some("labels line 1: frame 0: MOT frames are 1-based"), "frame 0");
        assert_eq!(
            error_of("1,1,0,0,0,4").as_deref(),
            Some("labels line 1: box 0x4: width and height must be positive"),
            "empty box"
        );
        assert!(
            error_of("1,x,0,0,4,4").is_some_and(|e| e.starts_with("labels line 1: id \"x\": ")),
            "a bad number names the field and its text"
        );
    }
}
