clearinfo

# GUI to select the directory, pitch, amplitude, and file type
form Normalize Amplitude in sound files
    folder: "Input folder", "sounds/words"
    folder: "Output folder", "sounds/words"
    comment: "What amplitude do you want to set to?"
    positive: "New absolute peak", "0.99"
    boolean: "Normalize pitch", 1
    natural: "New pitch (Hz)", "200"
    sentence: "Suffix", ""
endform


input_folder$ = input_folder$ + "/"
output_folder$ = output_folder$ + "/"
output_file$ = output_folder$ + "data.csv"
sep$ = ","
header$ = "word" + sep$ + "duration"
writeFileLine: output_file$,  header$

# Loop through all files of the selected type in the directory
inDirWavs$ = input_folder$ + "*.wav"
wavList = Create Strings as file list: "wavList", inDirWavs$
selectObject: wavList
numFiles = Get number of strings

# Check if any files were found
if numFiles = 0
    exit Please place sound files in the selected directory.
endif

for fileNum from 1 to numFiles
	selectObject: wavList
	wavFile$ = Get string: fileNum
	wav = Read from file: input_folder$ + wavFile$
    
	objectname$ = selected$ ("Sound", 1)

	duration = Get total duration

    # Scale peak amplitude
    Scale peak... 'New_absolute_peak'

	Create PitchTier... pitchtier 0.0 'duration'
	Add point... 'duration' 'New_pitch'
 
    # Create Manipulation from the Sound
	selectObject: "Sound " +  objectname$
    To Manipulation... 0.01 75 800

    # Replace pitch tier with a flat pitch
    if normalize_pitch
        plus PitchTier pitchtier
        Replace pitch tier
    endif

    # Resynthesize the audio with flat pitch
	selectObject: "Manipulation " +  objectname$
	Get resynthesis (overlap-add)
    
    # Save data
    duration_string$ = "'duration'"
    data$ = objectname$ + sep$ + "'duration'"
    appendFileLine: output_file$, data$

    # Save the processed file
    fn$ = output_folder$ + objectname$ + suffix$ + ".wav"
	Write to WAV file... 'fn$'
	
	removeObject: "Manipulation " +  objectname$, "PitchTier pitchtier"

endfor

pauseScript: "Done! The script ran with no errors."
