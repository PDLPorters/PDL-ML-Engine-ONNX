use strict;
use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL::LiteF;
use PDL::ML::Engine::ONNX;

# load(device => 'ane') warns if the model has fp32 weights and no fp16 weights.

my $dir = tempdir(CLEANUP => 1);
my ($FLOAT, $INT64, $FLOAT16) = (1, 7, 10);    # TensorProto.DataType

sub varint {
    my ($n) = @_;
    my $out = '';
    while ($n >= 0x80) { $out .= chr(($n & 0x7F) | 0x80); $n >>= 7; }
    return $out . chr $n;
}
sub pb_int   { my ($field, $v) = @_; return varint($field << 3) . varint($v) }
sub pb_bytes { my ($field, $v) = @_; return varint($field << 3 | 2) . varint(length $v) . $v }
sub node {
    my ($op, $in, $out, @attr) = @_;
    return pb_bytes(1, join('', map { pb_bytes(1, $_) } @$in) . pb_bytes(2, $out) . pb_bytes(4, $op) . join '', @attr);
}
sub cast_to { return pb_bytes(5, pb_bytes(1, 'to') . pb_int(3, $_[0]) . pb_int(20, 2)) }
sub value_info {
    return pb_bytes(1, $_[0]) . pb_bytes(2, pb_bytes(1, pb_int(1, $FLOAT) . pb_bytes(2, pb_bytes(1, pb_int(1, 3)))));
}
# Three weights of 2. The name follows the values, to check that they are skipped.
sub tensor {
    my ($name, $type) = @_;
    my $raw = $type == $FLOAT ? pack('f<3', (2) x 3) : $type == $FLOAT16 ? pack('v3', (0x4000) x 3) : pack('V6', (2, 0) x 3);
    return pb_int(1, 3) . pb_int(2, $type) . pb_bytes(9, $raw) . pb_bytes(8, $name);
}
sub write_file {
    my ($name, $bytes) = @_;
    open my $fh, '>:raw', "$dir/$name" or die "open $dir/$name: $!";
    print {$fh} $bytes;
    close $fh or die "close $dir/$name: $!";
    return "$dir/$name";
}
# X and Y are float[3] in every model, also in those with fp16 weights.
sub write_model {
    my ($name, @graph) = @_;
    my $graph = join('', @graph) . pb_bytes(2, $name) . pb_bytes(11, value_info('X')) . pb_bytes(12, value_info('Y'));
    return write_file("$name.onnx", pb_int(1, 7) . pb_bytes(7, $graph) . pb_bytes(8, pb_int(2, 13)));
}

my @fp32_nodes = (node('Mul', ['X', 'W'], 'Y'));
my @fp16_nodes = (
    node('Cast', ['X'], 'X16', cast_to($FLOAT16)),
    node('Mul', ['X16', 'W'], 'Y16'),
    node('Cast', ['Y16'], 'Y', cast_to($FLOAT)),
);
sub constant { return node('Constant', [], $_[0], pb_bytes(5, pb_bytes(1, 'value') . pb_bytes(5, tensor($_[0], $_[1])) . pb_int(20, 4))) }

my %model = (
    fp32          => write_model('fp32', @fp32_nodes, pb_bytes(5, tensor('W', $FLOAT))),
    fp32_constant => write_model('fp32_constant', constant('W', $FLOAT), @fp32_nodes),
    fp16          => write_model('fp16', @fp16_nodes, pb_bytes(5, tensor('W', $FLOAT16))),
    fp16_constant => write_model('fp16_constant', constant('W', $FLOAT16), @fp16_nodes),
    mixed         => write_model('mixed', @fp16_nodes[0, 1], node('Cast', ['Y16'], 'Y32', cast_to($FLOAT)),
        node('Mul', ['Y32', 'V'], 'Y'), map { pb_bytes(5, $_) } tensor('W', $FLOAT16), tensor('V', $FLOAT)),
    no_weights    => write_model('no_weights', node('Identity', ['X'], 'Y')),
    int64         => write_model('int64', node('Cast', ['X'], 'XI', cast_to($INT64)), node('Mul', ['XI', 'W'], 'YI'),
        node('Cast', ['YI'], 'Y', cast_to($FLOAT)), pb_bytes(5, tensor('W', $INT64))),
);
my %only_fp32 = (fp32 => 1, fp32_constant => 1);

subtest 'the test models are valid' => sub {
    for my $name (sort keys %model) {
        my $factor = $name eq 'no_weights' ? 1 : $name eq 'mixed' ? 4 : 2;
        my $out = PDL::ML::Engine::ONNX->load($model{$name}, device => 'cpu')->predict(float(1, 2, 3));
        ok(all($out == $factor * float(1, 2, 3)), $name);
    }
};

subtest 'types of the weights' => sub {
    is(PDL::ML::Engine::ONNX::_has_only_fp32_weights($model{$_}), $only_fp32{$_} // 0, $_) for sort keys %model;
};

subtest 'a file that cannot be read as ONNX gives no warning and does not die' => sub {
    open my $fh, '<:raw', $model{fp32} or die "open: $!";
    my $bytes = do { local $/; <$fh> };
    close $fh;
    my $check = \&PDL::ML::Engine::ONNX::_has_only_fp32_weights;
    my $wrong = 0;
    my $at_end_of_field = length($bytes) - length(pb_bytes(8, pb_int(2, 13)));
    for my $length (0 .. length($bytes) - 1) {
        next if $length == $at_end_of_field;    # still a complete message
        $wrong++ if $check->(write_file('cut.onnx', substr $bytes, 0, $length));
    }
    is($wrong, 0, 'cut at any length');
    is($check->(write_file('junk.onnx', "\xFF" x 100)), 0, 'not a protobuf message');
    is($check->("$dir/missing.onnx"), 0, 'missing file');
};

sub warnings_of_load {
    my ($name, %opts) = @_;
    my @warnings;
    local $SIG{__WARN__} = sub { push @warnings, @_ };
    PDL::ML::Engine::ONNX->load($model{$name}, %opts);
    return @warnings;
}
sub check_load {
    my @got = warnings_of_load('fp32', device => 'ane');
    is(scalar(@got), 1, 'fp32 on ane: one warning');
    like($got[0] // '', qr/\Q$model{fp32}\E.*Neural Engine at \Q$0\E line/, 'names the model and the line of the caller');
    is(scalar(warnings_of_load($_, device => 'ane')), 0, "$_ on ane: none") for grep { !$only_fp32{$_} } sort keys %model;
    is(scalar(warnings_of_load('fp32', device => $_)), 0, "fp32 on $_: none") for qw(cpu coreml auto);
    is(scalar(warnings_of_load('fp32', device => 'coreml', coreml => { enable_on_subgraphs => 1 })), 0, 'fp32 on coreml with an option: none');
    is(scalar(warnings_of_load('fp32', device => 'ane', coreml => { compute_units => $_ })), 0, "fp32 on ane with $_: none")
        for qw(CPUOnly CPUAndNeuralEngine);
    is(scalar(warnings_of_load('fp32', device => 'ane', coreml => { model_format => 'NeuralNetwork' })), 0, 'NeuralNetwork: none');
    is(scalar(warnings_of_load('fp32', device => 'ane', coreml => { enable_on_subgraphs => 1 })), 1, 'another option: one warning');
    is(scalar(warnings_of_load('fp32', device => 'ane', coreml => undef)), 1, 'coreml => undef: one warning');
    is(scalar(warnings_of_load('fp32', device => 'ane', coreml => 'bad')), 1, 'coreml that is not a hashref is ignored, as before');
}

subtest 'load, without creating a CoreML session' => sub {
    no warnings 'redefine';
    local *PDL::ML::Engine::ONNX::available_devices = sub { return qw(coreml ane cpu) };
    local *PDL::ML::Engine::ONNX::load_session      = sub { return };
    check_load();
};

if (grep { $_ eq 'ane' } PDL::ML::Engine::ONNX->available_devices) {
    subtest 'load with CoreML' => \&check_load;
}

done_testing;
